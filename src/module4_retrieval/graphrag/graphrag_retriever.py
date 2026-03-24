"""
Module 4 - GraphRAG Retriever
================================
Implements local + global + hybrid GraphRAG retrieval.

LOCAL retrieval (entity-centric):
  1. NER on query → find seed entity nodes in Neo4j
  2. K-hop expansion (1-3 hops) + community context
  3. Dense retrieval on community summaries of neighboring communities

GLOBAL retrieval (community-centric):
  1. Embed query
  2. Retrieve relevant community summaries via semantic similarity
  3. Assemble hierarchical context from multiple community reports

HYBRID retrieval:
  1. Run both local and global
  2. Merge with weighted combination
  3. Add dense (Pinecone) + sparse (BM25) results
  4. RRF fusion
"""

from __future__ import annotations
import re
import numpy as np

from src.graph.neo4j_client import Neo4jClient
from src.module4_retrieval.graphrag.community_summarizer import CommunitySummarizer


class GraphRAGRetriever:

    def __init__(self, client: Neo4jClient, summarizer: CommunitySummarizer):
        self.client = client
        self.summarizer = summarizer
        self._community_summaries: dict[int, str] = {}
        self._community_embeds: np.ndarray | None = None
        self._community_ids: list[int] = []
        self._embed_model = None
        self._load_index()

    def _load_embed_model(self):
        try:
            from FlagEmbedding import BGEM3FlagModel
            from src.config import settings
            self._embed_model = BGEM3FlagModel(settings.bge_model_name, use_fp16=True)
        except Exception as e:
            print(f"[M4-GraphRAG] Embedding model unavailable: {e}")

    def _load_index(self):
        """Load community summaries and build embedding index."""
        self._community_summaries = self.summarizer.load_all_summaries()
        if not self._community_summaries:
            return
        self._load_embed_model()
        if self._embed_model and self._community_summaries:
            ids = list(self._community_summaries.keys())
            texts = [self._community_summaries[i] for i in ids]
            output = self._embed_model.encode(
                texts, return_dense=True, return_sparse=False,
                return_colbert_vecs=False, batch_size=16,
            )
            self._community_embeds = np.array(output["dense_vecs"])
            self._community_ids = ids
            print(f"[M4-GraphRAG] Indexed {len(ids)} community summaries")

    def _encode_query(self, query: str) -> np.ndarray | None:
        if not self._embed_model:
            return None
        output = self._embed_model.encode(
            query, return_dense=True, return_sparse=False, return_colbert_vecs=False,
        )
        vecs = np.array(output["dense_vecs"])
        return vecs if vecs.ndim == 1 else vecs[0]

    # ── Entity extraction from query ─────────────────────────────────────────

    def _extract_query_entities(self, query: str) -> dict:
        technique_ids = re.findall(r"T\d{4}(?:\.\d{3})?", query)
        cve_ids = re.findall(r"CVE-\d{4}-\d+", query, re.IGNORECASE)
        capec_ids = re.findall(r"CAPEC-\d+", query, re.IGNORECASE)

        # Lookup actor/malware names in graph
        rows = self.client.run(
            "MATCH (n) WHERE (n:ThreatActor OR n:Malware OR n:Tool OR n:IntrusionSet "
            "                  OR n:AttackCampaign) "
            "AND toLower(n.name) CONTAINS toLower($q) "
            "RETURN labels(n)[0] as label, n.name as name LIMIT 10",
            {"q": query[:50]},
        )
        entity_names = [r["name"] for r in rows]

        return {
            "technique_ids": technique_ids,
            "cve_ids": cve_ids,
            "capec_ids": capec_ids,
            "entity_names": entity_names,
        }

    # ── Local retrieval ───────────────────────────────────────────────────────

    def retrieve_local(self, query: str, hops: int = 2, top_k: int = 30) -> list[dict]:
        """
        Seed-based k-hop subgraph expansion.
        Returns a list of context items (nodes + relationships as text).
        """
        entities = self._extract_query_entities(query)
        all_ids = entities["technique_ids"] + entities["cve_ids"]
        all_names = entities["entity_names"]
        results = []

        if not all_ids and not all_names:
            return results

        # K-hop neighborhood
        try:
            rows = self.client.run(
                """
                MATCH (seed)
                WHERE seed.mitre_id IN $all_ids OR seed.name IN $all_names
                  OR seed.cve_id IN $all_ids
                MATCH path = (seed)-[*1..2]-(related)
                RETURN DISTINCT
                  labels(related)[0] as type,
                  coalesce(related.name, related.value, related.mitre_id) as name,
                  related.mitre_id as mitre_id,
                  related.description as desc,
                  related.community_id as community_id
                LIMIT 80
                """,
                {"all_ids": all_ids, "all_names": all_names},
            )
            for i, row in enumerate(rows):
                name = row.get("name", "")
                label = row.get("type", "Unknown")
                desc = (row.get("desc") or "")[:200]
                results.append({
                    "id": f"graphrag_local_{label}_{name}_{i}",
                    "score": 1.0 / (i + 1),
                    "channel": "graphrag_local",
                    "metadata": {
                        "node_type": label,
                        "name": name,
                        "mitre_id": row.get("mitre_id", ""),
                        "community_id": row.get("community_id"),
                        "text": f"[{label}] {name}: {desc}",
                        "text_preview": f"[{label}] {name}",
                        "source": "GraphRAG_LOCAL",
                    },
                })
        except Exception as e:
            print(f"  [M4-GraphRAG] Local retrieval error: {e}")

        # Add community summaries for neighboring communities
        community_ids = set()
        for r in results:
            cid = r["metadata"].get("community_id")
            if cid is not None:
                community_ids.add(cid)

        for cid in list(community_ids)[:5]:
            summary = self._community_summaries.get(cid, "")
            if summary:
                results.append({
                    "id": f"graphrag_community_{cid}",
                    "score": 0.8,
                    "channel": "graphrag_community",
                    "metadata": {
                        "node_type": "CommunityReport",
                        "name": f"Community {cid}",
                        "community_id": cid,
                        "text": summary,
                        "text_preview": summary[:200],
                        "source": "GraphRAG_COMMUNITY",
                    },
                })

        return results[:top_k]

    # ── Global retrieval ──────────────────────────────────────────────────────

    def retrieve_global(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Community-summary-based global retrieval.
        Ranks community reports by semantic similarity to query.
        """
        if not self._community_embeds is not None and len(self._community_summaries) == 0:
            return []

        results = []

        # Semantic search over community summaries
        if self._community_embeds is not None and len(self._community_embeds) > 0:
            query_vec = self._encode_query(query)
            if query_vec is not None:
                q_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
                m_norm = self._community_embeds / (
                    np.linalg.norm(self._community_embeds, axis=1, keepdims=True) + 1e-10
                )
                sims = m_norm @ q_norm
                top_indices = np.argsort(sims)[::-1][:top_k]

                for rank, idx in enumerate(top_indices):
                    cid = self._community_ids[idx]
                    sim = float(sims[idx])
                    if sim < 0.3:
                        break
                    summary = self._community_summaries[cid]
                    results.append({
                        "id": f"graphrag_global_{cid}",
                        "score": sim,
                        "channel": "graphrag_global",
                        "metadata": {
                            "node_type": "CommunityReport",
                            "name": f"Community {cid}",
                            "community_id": cid,
                            "text": summary,
                            "text_preview": summary[:200],
                            "source": "GraphRAG_GLOBAL",
                        },
                    })
        else:
            # Fallback: return top communities by size
            rows = self.client.run(
                "MATCH (cr:CommunityReport) "
                "RETURN cr.community_id as cid, cr.summary as summary "
                "ORDER BY cr.member_count DESC LIMIT $k",
                {"k": top_k},
            )
            for row in rows:
                results.append({
                    "id": f"graphrag_global_{row['cid']}",
                    "score": 0.5,
                    "channel": "graphrag_global",
                    "metadata": {
                        "node_type": "CommunityReport",
                        "name": f"Community {row['cid']}",
                        "community_id": row["cid"],
                        "text": row["summary"],
                        "text_preview": row["summary"][:200],
                        "source": "GraphRAG_GLOBAL",
                    },
                })

        return results

    # ── Hybrid retrieval ──────────────────────────────────────────────────────

    def retrieve(self, query: str, mode: str = "hybrid", top_k: int = 40) -> list[dict]:
        """
        mode: 'local' | 'global' | 'hybrid'
        """
        if mode == "local":
            return self.retrieve_local(query, top_k=top_k)
        elif mode == "global":
            return self.retrieve_global(query, top_k=top_k)
        else:
            # Hybrid: merge local + global, deduplicate, sort by score
            local = self.retrieve_local(query, top_k=top_k)
            global_ = self.retrieve_global(query, top_k=top_k // 2)
            seen = set()
            merged = []
            for r in local + global_:
                if r["id"] not in seen:
                    seen.add(r["id"])
                    merged.append(r)
            merged.sort(key=lambda x: x["score"], reverse=True)
            return merged[:top_k]

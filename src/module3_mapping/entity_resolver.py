"""
Module 3 - Entity Resolver
============================
Links report-sourced entities (Module 2) to canonical MITRE ATT&CK nodes (Module 1)
via SAME_AS edges.

Strategy (multi-stage):
  1. Exact name match (case-insensitive)
  2. Alias match (name matches any alias in MITRE node)
  3. Fuzzy match (RapidFuzz token-sort-ratio ≥ 88)
  4. Embedding similarity (BGE-M3 cosine ≥ 0.85) — for actors and malware/tools

Produces SAME_AS edges with:
  confidence: float (based on match method)
  match_method: exact|alias|fuzzy|embedding
  source: MODULE3_RESOLVER
"""

from __future__ import annotations
import numpy as np
from rapidfuzz import fuzz

from src.graph.neo4j_client import Neo4jClient
from src.config import settings


FUZZY_THRESHOLD = 88      # RapidFuzz token_sort_ratio
EMBED_THRESHOLD = 0.85    # Cosine similarity


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


class EntityResolver:
    """
    Resolves ThreatActor, Malware, and Tool nodes from reports to MITRE nodes.
    Creates SAME_AS edges in Neo4j.
    """

    def __init__(self, client: Neo4jClient, use_embeddings: bool = True):
        self.client = client
        self.use_embeddings = use_embeddings
        self._embed_model = None
        if use_embeddings:
            self._load_embed_model()

    def _load_embed_model(self):
        try:
            from FlagEmbedding import BGEM3FlagModel
            self._embed_model = BGEM3FlagModel(settings.bge_model_name, use_fp16=True)
            print("[M3] BGE-M3 embedding model loaded for entity resolution")
        except Exception as e:
            print(f"[M3] Warning: embedding model unavailable ({e}). Using fuzzy only.")
            self.use_embeddings = False

    def _encode(self, texts: list[str]) -> np.ndarray:
        output = self._embed_model.encode(
            texts, return_dense=True, return_sparse=False,
            return_colbert_vecs=False, batch_size=32,
        )
        return np.array(output["dense_vecs"])

    # ── Load MITRE nodes for a label ──────────────────────────────────────────

    def _load_mitre_nodes(self, label: str) -> list[dict]:
        rows = self.client.run(
            f"MATCH (n:{label}) WHERE n.source = 'MITRE_STIX' "
            f"RETURN n.mitre_id as mitre_id, n.name as name, "
            f"n.aliases as aliases, n.aliases_text as aliases_text",
        )
        return rows

    def _load_report_nodes(self, label: str) -> list[dict]:
        rows = self.client.run(
            f"MATCH (n:{label}) WHERE n.source = 'REPORT_NLP' "
            f"RETURN n.name as name",
        )
        return rows

    # ── Matching logic ────────────────────────────────────────────────────────

    def _try_match(
        self,
        report_name: str,
        mitre_nodes: list[dict],
        mitre_embeds: np.ndarray | None,
    ) -> tuple[str | None, float, str]:
        """
        Returns (mitre_id, confidence, method) or (None, 0, '').
        """
        rn_lower = report_name.strip().lower()

        # Stage 1: Exact match
        for node in mitre_nodes:
            if node["name"].strip().lower() == rn_lower:
                return node["mitre_id"], 0.99, "exact"

        # Stage 2: Alias match
        for node in mitre_nodes:
            aliases = node.get("aliases") or []
            aliases_text = (node.get("aliases_text") or "").lower()
            for alias in aliases:
                if alias.strip().lower() == rn_lower:
                    return node["mitre_id"], 0.95, "alias"
            if rn_lower in aliases_text:
                return node["mitre_id"], 0.90, "alias"

        # Stage 3: Fuzzy match
        best_score = 0
        best_node = None
        for node in mitre_nodes:
            candidates = [node["name"]] + (node.get("aliases") or [])
            for c in candidates:
                score = fuzz.token_sort_ratio(rn_lower, c.lower())
                if score > best_score:
                    best_score = score
                    best_node = node
        if best_score >= FUZZY_THRESHOLD and best_node:
            confidence = 0.5 + (best_score - FUZZY_THRESHOLD) / (100 - FUZZY_THRESHOLD) * 0.35
            return best_node["mitre_id"], round(confidence, 3), "fuzzy"

        # Stage 4: Embedding similarity
        if self.use_embeddings and mitre_embeds is not None and len(mitre_embeds) > 0:
            query_vec = self._encode([report_name])[0]
            sims = np.array([_cosine(query_vec, mv) for mv in mitre_embeds])
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])
            if best_sim >= EMBED_THRESHOLD:
                return mitre_nodes[best_idx]["mitre_id"], round(best_sim * 0.9, 3), "embedding"

        return None, 0.0, ""

    # ── Resolve a single entity type ──────────────────────────────────────────

    def resolve_entity_type(self, report_label: str, mitre_label: str):
        """
        For each report-sourced node of type report_label,
        find the best matching MITRE node of mitre_label and create SAME_AS.
        """
        mitre_nodes = self._load_mitre_nodes(mitre_label)
        report_nodes = self._load_report_nodes(report_label)
        if not mitre_nodes or not report_nodes:
            return 0

        # Pre-compute embeddings for all MITRE nodes
        mitre_embeds = None
        if self.use_embeddings and self._embed_model:
            mitre_texts = [n["name"] for n in mitre_nodes]
            mitre_embeds = self._encode(mitre_texts)

        created = 0
        for rn in report_nodes:
            report_name = rn["name"]
            mitre_id, conf, method = self._try_match(report_name, mitre_nodes, mitre_embeds)
            if mitre_id:
                try:
                    self.client.run(
                        f"MATCH (report_node:{report_label} {{name: $rname}}) "
                        f"MATCH (mitre_node:{mitre_label} {{mitre_id: $mid}}) "
                        f"MERGE (report_node)-[r:SAME_AS]->(mitre_node) "
                        f"SET r.confidence=$conf, r.match_method=$method, "
                        f"r.source='MODULE3_RESOLVER'",
                        {
                            "rname": report_name, "mid": mitre_id,
                            "conf": conf, "method": method,
                        },
                    )
                    created += 1
                    print(f"  [M3] SAME_AS: '{report_name}' → {mitre_id} ({method}, {conf:.2f})")
                except Exception as e:
                    pass
        return created

    # ── Full resolution run ───────────────────────────────────────────────────

    def run_all(self) -> dict:
        print("\n[M3] === Entity Resolution ===")
        results = {}

        pairs = [
            ("ThreatActor",   "ThreatActor"),
            ("Malware",       "Malware"),
            ("Tool",          "Tool"),
            ("AttackCampaign","Campaign"),
            ("IntrusionSet",  "ThreatActor"),  # intrusion sets may map to MITRE groups
        ]
        for report_label, mitre_label in pairs:
            n = self.resolve_entity_type(report_label, mitre_label)
            results[f"{report_label}->{mitre_label}"] = n
            print(f"  Created {n} SAME_AS edges: {report_label} -> {mitre_label}")

        total = sum(results.values())
        print(f"[M3] Entity resolution complete: {total} SAME_AS edges created")
        return results

"""
Module 3 - TTP Aligner
========================
Maps report-extracted attack descriptions and vulnerability nodes
to canonical MITRE ATT&CK Technique nodes.

Two strategies:
  1. Exact/alias ID match (if mitre_technique_id already set on node)
  2. BGE-M3 semantic similarity against all technique embeddings

Creates MAPS_TO edges:
  (Vulnerability|AttackCampaign|Tool|Malware) -[MAPS_TO]-> Technique
  with confidence, mapping_method, evidence_text
"""

from __future__ import annotations
import json
import numpy as np
import os

from src.config import settings
from src.graph.neo4j_client import Neo4jClient


SEMANTIC_THRESHOLD = 0.68   # minimum cosine similarity for semantic mapping


def _cosine_batch(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    q_norm = query / (np.linalg.norm(query) + 1e-10)
    m_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    return m_norm @ q_norm


class TTPAligner:

    def __init__(self, client: Neo4jClient):
        self.client = client
        self._embed_model = None
        self._tech_embeddings: np.ndarray | None = None
        self._tech_ids: list[str] = []
        self._tech_names: list[str] = []
        self._load_model_and_techniques()

    def _load_model_and_techniques(self):
        try:
            from FlagEmbedding import BGEM3FlagModel
            self._embed_model = BGEM3FlagModel(settings.bge_model_name, use_fp16=True)
            print("[M3] TTPAligner: loading technique embeddings...")
            self._build_technique_index()
        except Exception as e:
            print(f"[M3] Warning: TTPAligner embedding model unavailable ({e})")

    def _build_technique_index(self):
        """Load all MITRE techniques from Neo4j and embed them."""
        rows = self.client.run(
            "MATCH (t:Technique) WHERE t.source = 'MITRE_STIX' "
            "RETURN t.mitre_id as tid, t.name as name, t.description as desc LIMIT 5000"
        )
        if not rows:
            print("[M3] Warning: No MITRE techniques found in Neo4j for TTPAligner")
            return

        self._tech_ids = [r["tid"] for r in rows]
        self._tech_names = [r["name"] for r in rows]

        # Build rich text for embedding
        texts = [
            f"{r['name']}: {(r.get('desc') or '')[:300]}"
            for r in rows
        ]
        output = self._embed_model.encode(
            texts, return_dense=True, return_sparse=False,
            return_colbert_vecs=False, batch_size=32,
        )
        self._tech_embeddings = np.array(output["dense_vecs"])
        print(f"[M3] TTPAligner: indexed {len(self._tech_ids)} techniques")

    def _map_by_id(self, technique_id: str) -> tuple[str | None, float]:
        """Return technique ID if it exists in MITRE graph."""
        if not technique_id:
            return None, 0.0
        tid = technique_id.strip().upper()
        rows = self.client.run(
            "MATCH (t:Technique {mitre_id: $tid}) RETURN t.mitre_id as tid",
            {"tid": tid},
        )
        if rows:
            return rows[0]["tid"], 0.99
        return None, 0.0

    def _map_by_semantic(self, text: str) -> tuple[str | None, float]:
        """Map a description to the most similar MITRE technique."""
        if not self._embed_model or self._tech_embeddings is None:
            return None, 0.0
        output = self._embed_model.encode(
            text, return_dense=True, return_sparse=False, return_colbert_vecs=False,
        )
        query_vec = np.array(output["dense_vecs"])
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)[0]
        sims = _cosine_batch(query_vec, self._tech_embeddings)
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim >= SEMANTIC_THRESHOLD:
            return self._tech_ids[best_idx], round(best_sim, 4)
        return None, 0.0

    def _create_maps_to_edge(
        self,
        src_label: str,
        src_name: str,
        tech_id: str,
        confidence: float,
        method: str,
        evidence: str = "",
    ):
        self.client.run(
            f"MATCH (src:{src_label}) WHERE src.name = $sname OR src.cve_id = $sname "
            f"MATCH (tgt:Technique {{mitre_id: $tid}}) "
            f"MERGE (src)-[r:MAPS_TO]->(tgt) "
            f"SET r.confidence=$conf, r.mapping_method=$method, "
            f"r.evidence_text=$ev, r.source='MODULE3_TTP'",
            {
                "sname": src_name, "tid": tech_id,
                "conf": confidence, "method": method, "ev": evidence,
            },
        )

    # ── Per-entity-type alignment ─────────────────────────────────────────────

    def align_vulnerabilities(self) -> int:
        """Map Vulnerability nodes to MITRE techniques (via ID first, then semantic)."""
        rows = self.client.run(
            "MATCH (v:Vulnerability) "
            "RETURN v.name as name, v.mitre_technique_id as tid, "
            "v.description as desc, v.cve_id as cve"
        )
        count = 0
        for row in rows:
            tech_id = row.get("tid") or ""
            name = row["name"]
            # Try ID first
            mapped_id, conf = self._map_by_id(tech_id)
            method = "id_match"
            if not mapped_id:
                # Semantic on description
                desc = row.get("desc") or name
                mapped_id, conf = self._map_by_semantic(desc)
                method = "semantic"
            if mapped_id:
                try:
                    self._create_maps_to_edge("Vulnerability", name, mapped_id, conf, method)
                    count += 1
                except Exception:
                    pass
        print(f"  [M3] Mapped {count} vulnerabilities to techniques")
        return count

    def align_attack_campaigns(self) -> int:
        """Map AttackCampaign descriptions to techniques (semantic)."""
        rows = self.client.run(
            "MATCH (ac:AttackCampaign) "
            "RETURN ac.name as name, ac.description as desc, ac.objective as obj"
        )
        count = 0
        for row in rows:
            text = f"{row.get('name','')} {row.get('desc','')} {row.get('obj','')}".strip()
            mapped_id, conf = self._map_by_semantic(text)
            if mapped_id and conf >= 0.72:  # higher threshold for campaigns
                try:
                    self._create_maps_to_edge("AttackCampaign", row["name"], mapped_id, conf, "semantic")
                    count += 1
                except Exception:
                    pass
        print(f"  [M3] Mapped {count} attack campaigns to techniques")
        return count

    def align_malware_tools(self) -> int:
        """Map Malware/Tool nodes to MITRE techniques via STIX software ID or semantic."""
        count = 0
        for label in ["Malware", "Tool"]:
            rows = self.client.run(
                f"MATCH (n:{label}) WHERE n.source = 'REPORT_NLP' "
                f"RETURN n.name as name, n.mitre_software_id as sid, n.description as desc"
            )
            for row in rows:
                # If we have a STIX software ID, link via USES relationships from MITRE
                sid = row.get("sid") or ""
                if sid:
                    try:
                        # Copy USES relationships from MITRE software to report node
                        self.client.run(
                            f"MATCH (mitre_sw:{label} {{mitre_id: $sid}})-[:USES]->(tech:Technique) "
                            f"MATCH (report_sw:{label} {{name: $name}}) "
                            f"MERGE (report_sw)-[r:MAPS_TO]->(tech) "
                            f"SET r.confidence=0.95, r.mapping_method='stix_id', r.source='MODULE3_TTP'",
                            {"sid": sid, "name": row["name"]},
                        )
                        count += 1
                    except Exception:
                        pass
                else:
                    desc = row.get("desc") or row["name"]
                    mapped_id, conf = self._map_by_semantic(desc)
                    if mapped_id and conf >= 0.70:
                        try:
                            self._create_maps_to_edge(label, row["name"], mapped_id, conf, "semantic")
                            count += 1
                        except Exception:
                            pass
        print(f"  [M3] Mapped {count} malware/tool nodes to techniques")
        return count

    def run_all(self) -> dict:
        print("\n[M3] === TTP Alignment ===")
        results = {
            "vulnerabilities": self.align_vulnerabilities(),
            "attack_campaigns": self.align_attack_campaigns(),
            "malware_tools": self.align_malware_tools(),
        }
        total = sum(results.values())
        print(f"[M3] TTP alignment complete: {total} MAPS_TO edges created")
        return results

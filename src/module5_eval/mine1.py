"""
Module 5 - MINE1: Knowledge Graph Completion Evaluation
=========================================================
Evaluates the quality of the knowledge graph itself via link prediction.

Metrics:
  MRR    - Mean Reciprocal Rank (primary KG quality metric)
  Hits@1 - Fraction where ground truth is ranked #1
  Hits@5 - Fraction where ground truth is in top-5
  Hits@10 - Fraction where ground truth is in top-10

Test triples are sampled from:
  1. MITRE USES relationships (high confidence ground truth)
  2. MAPS_TO edges created by Module 3 (test generalization)
  3. SAME_AS edges (entity resolution quality)

For each test triple (head, relation, ?tail):
  - Rank the tail against all candidate nodes by embedding similarity
  - Compute rank of ground-truth tail

Two evaluation modes:
  MINE1-KG:    Evaluate on held-out MITRE KG edges (pure KG quality)
  MINE1-CROSS: Evaluate on cross-graph bridge edges (module 3 quality)
"""

from __future__ import annotations
import json
import random
import numpy as np
from collections import defaultdict

from src.graph.neo4j_client import Neo4jClient


def _cosine_batch(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    q_norm = query / (np.linalg.norm(query) + 1e-10)
    m_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    return m_norm @ q_norm


class MINE1Evaluator:
    """
    Knowledge Graph Completion evaluator.
    Requires GNN embeddings to have been computed (Module 4 GNN training).
    """

    def __init__(self, client: Neo4jClient):
        self.client = client
        self._embeddings = None
        self._node_id_map = {}
        self._node_metadata = []
        self._load_embeddings()

    def _load_embeddings(self):
        try:
            from src.module4_retrieval.gnn.trainer import GNNTrainer
            self._embeddings, meta = GNNTrainer.load_embeddings()
            self._node_id_map = meta.get("node_id_map", {})
            self._node_metadata = meta.get("node_metadata", [])
            print(f"[M5-MINE1] Loaded {len(self._embeddings)} GNN embeddings")
        except FileNotFoundError:
            print("[M5-MINE1] Warning: GNN embeddings not found. Run M4 GNN training first.")

    def _get_node_idx(self, label: str, name: str) -> int | None:
        key = f"{label}::{name}"
        return self._node_id_map.get(key)

    def _sample_test_triples(
        self,
        relation: str,
        src_labels: list[str],
        tgt_label: str,
        n_samples: int = 200,
    ) -> list[tuple[str, str, str, str, str]]:
        """
        Returns list of (src_label, src_name, relation, tgt_label, tgt_name).
        """
        src_label_clause = json.dumps(src_labels)
        rows = self.client.run(
            f"MATCH (src)-[r:{relation}]->(tgt:{tgt_label}) "
            f"WHERE any(l IN labels(src) WHERE l IN {src_label_clause}) "
            f"RETURN labels(src)[0] as sl, coalesce(src.name, src.mitre_id) as sn, "
            f"coalesce(tgt.name, tgt.mitre_id) as tn "
            f"LIMIT {n_samples * 3}"
        )
        if not rows:
            return []
        random.shuffle(rows)
        triples = []
        for row in rows[:n_samples]:
            triples.append((row["sl"], row["sn"], relation, tgt_label, row["tn"]))
        return triples

    def _rank_tail(
        self,
        head_label: str,
        head_name: str,
        true_tail_label: str,
        true_tail_name: str,
        candidate_label: str,
    ) -> int | None:
        """
        Rank true tail among all candidates of the same label.
        Returns 1-based rank, or None if node not in embedding index.
        """
        if self._embeddings is None:
            return None

        head_idx = self._get_node_idx(head_label, head_name)
        true_idx = self._get_node_idx(true_tail_label, true_tail_name)
        if head_idx is None or true_idx is None:
            return None

        # Get all candidate indices with same label
        candidate_indices = [
            m["idx"] for m in self._node_metadata
            if m.get("label") == candidate_label
        ]
        if not candidate_indices or true_idx not in candidate_indices:
            return None

        head_vec = self._embeddings[head_idx]
        candidate_matrix = self._embeddings[candidate_indices]
        sims = _cosine_batch(head_vec, candidate_matrix)

        # Rank of true tail
        true_pos_in_candidates = candidate_indices.index(true_idx)
        rank = int(np.sum(sims > sims[true_pos_in_candidates])) + 1
        return rank

    def _compute_metrics(self, ranks: list[int]) -> dict:
        if not ranks:
            return {"mrr": 0.0, "hits@1": 0.0, "hits@5": 0.0, "hits@10": 0.0, "num_evaluated": 0}
        mrr = float(np.mean([1.0 / r for r in ranks]))
        return {
            "mrr": round(mrr, 4),
            "hits@1":  round(sum(r <= 1  for r in ranks) / len(ranks), 4),
            "hits@5":  round(sum(r <= 5  for r in ranks) / len(ranks), 4),
            "hits@10": round(sum(r <= 10 for r in ranks) / len(ranks), 4),
            "num_evaluated": len(ranks),
            "mean_rank": round(float(np.mean(ranks)), 2),
        }

    # ── MINE1-KG: MITRE ATT&CK completions ───────────────────────────────────

    def eval_mitre_kg(self, n_samples: int = 200) -> dict:
        """Evaluate link prediction on MITRE USES relationships."""
        print("\n[M5-MINE1] === MINE1-KG: MITRE ATT&CK Completion ===")
        results = {}

        # Test 1: ThreatActor USES Technique
        triples = self._sample_test_triples(
            "USES", ["ThreatActor"], "Technique", n_samples
        )
        ranks = []
        for sl, sn, rel, tl, tn in triples:
            r = self._rank_tail(sl, sn, tl, tn, "Technique")
            if r is not None:
                ranks.append(r)
        results["ThreatActor_USES_Technique"] = self._compute_metrics(ranks)

        # Test 2: Malware USES Technique
        triples = self._sample_test_triples(
            "USES", ["Malware"], "Technique", n_samples
        )
        ranks = []
        for sl, sn, rel, tl, tn in triples:
            r = self._rank_tail(sl, sn, tl, tn, "Technique")
            if r is not None:
                ranks.append(r)
        results["Malware_USES_Technique"] = self._compute_metrics(ranks)

        # Test 3: Mitigation MITIGATES Technique
        triples = self._sample_test_triples(
            "MITIGATES", ["Mitigation"], "Technique", min(n_samples, 100)
        )
        ranks = []
        for sl, sn, rel, tl, tn in triples:
            r = self._rank_tail(sl, sn, tl, tn, "Technique")
            if r is not None:
                ranks.append(r)
        results["Mitigation_MITIGATES_Technique"] = self._compute_metrics(ranks)

        # Print summary
        print("\n[M5-MINE1] MINE1-KG Results:")
        for key, metrics in results.items():
            print(f"  {key}:")
            for k, v in metrics.items():
                print(f"    {k}: {v}")

        return results

    # ── MINE1-CROSS: Cross-graph bridge evaluation ────────────────────────────

    def eval_cross_graph(self, n_samples: int = 100) -> dict:
        """Evaluate quality of Module 3 MAPS_TO and SAME_AS edges."""
        print("\n[M5-MINE1] === MINE1-CROSS: Cross-Graph Bridge Evaluation ===")
        results = {}

        # MAPS_TO quality: Vulnerability -> Technique
        triples = self._sample_test_triples(
            "MAPS_TO", ["Vulnerability"], "Technique", n_samples
        )
        ranks = []
        for sl, sn, rel, tl, tn in triples:
            r = self._rank_tail(sl, sn, tl, tn, "Technique")
            if r is not None:
                ranks.append(r)
        results["Vulnerability_MAPS_TO_Technique"] = self._compute_metrics(ranks)

        # SAME_AS quality: report ThreatActor -> MITRE ThreatActor
        triples = self._sample_test_triples(
            "SAME_AS", ["ThreatActor"], "ThreatActor", n_samples
        )
        ranks = []
        for sl, sn, rel, tl, tn in triples:
            r = self._rank_tail(sl, sn, tl, tn, "ThreatActor")
            if r is not None:
                ranks.append(r)
        results["ThreatActor_SAME_AS_ThreatActor"] = self._compute_metrics(ranks)

        # Print summary
        print("\n[M5-MINE1] MINE1-CROSS Results:")
        for key, metrics in results.items():
            print(f"  {key}:")
            for k, v in metrics.items():
                print(f"    {k}: {v}")

        return results

    def run_all(self, n_samples: int = 200) -> dict:
        results = {
            "mine1_kg": self.eval_mitre_kg(n_samples),
            "mine1_cross": self.eval_cross_graph(n_samples // 2),
        }
        return results

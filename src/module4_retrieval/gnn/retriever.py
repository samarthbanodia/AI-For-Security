"""
Module 4 - GNN Retriever
==========================
Uses trained GNN embeddings + attention weights for retrieval.

Scoring formula (from viyer repo + CtiErRe):
  score(node, query) = α · attention_weight(node)
                     + (1 - α) · cosine_similarity(gnn_embed(node), query_embed)

Where α = QUERY_ALPHA (default 0.45) balances structural importance vs semantic.

Additionally:
  - High-attention nodes from report graph get a +0.1 bonus (recency boost)
  - Technique nodes get scored with a technique-specific bonus
  - Returns ranked list with full metadata for context assembly
"""

from __future__ import annotations
import numpy as np
import re
from typing import Optional

import torch
from src.module4_retrieval.gnn.trainer import GNNTrainer, MODEL_PATH

QUERY_ALPHA = 0.45
TOP_K_DEFAULT = 15
REPORT_NODE_BONUS = 0.08


def _cosine_batch(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    q_norm = query / (np.linalg.norm(query) + 1e-10)
    m_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    return m_norm @ q_norm


class GNNRetriever:

    def __init__(self):
        self._embeddings: Optional[np.ndarray] = None
        self._attentions: Optional[np.ndarray] = None
        self._node_metadata: list[dict] = []
        self._node_id_map: dict[str, int] = {}
        self._embed_model = None
        self._gnn_model = None       # used to project query → 128-dim
        self._gnn_input_dim: int = 0
        self._loaded = False
        self._try_load()

    def _try_load(self):
        try:
            embeddings, metadata = GNNTrainer.load_embeddings()
            self._embeddings = embeddings
            self._node_metadata = metadata.get("node_metadata", [])
            self._node_id_map = metadata.get("node_id_map", {})
            self._gnn_input_dim = metadata.get("input_dim", 0)
            # Load persisted attention weights; fall back to uniform if not saved yet
            saved_attn = metadata.get("attention_weights")
            if saved_attn is not None:
                self._attentions = np.array(saved_attn, dtype=np.float32).flatten()
                print(f"[M4-GNN] Loaded attention weights (min={self._attentions.min():.4f}, max={self._attentions.max():.4f})")
            else:
                self._attentions = np.ones(len(self._embeddings), dtype=np.float32)
                print("[M4-GNN] No saved attention weights found, using uniform. Retrain to persist them.")
            self._loaded = True
            print(f"[M4-GNN] Loaded {len(self._embeddings)} GNN embeddings")
            self._load_gnn_projector()
        except FileNotFoundError:
            print("[M4-GNN] GNN embeddings not found. Run training pipeline first.")

    def _load_gnn_projector(self):
        """Load trained GNN weights so we can project query vectors to 128-dim."""
        import os
        if not os.path.exists(MODEL_PATH) or self._gnn_input_dim == 0:
            return
        try:
            from src.module4_retrieval.gnn.model import DualGraphGNN
            model = DualGraphGNN(input_dim=self._gnn_input_dim)
            model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
            model.eval()
            self._gnn_model = model
        except Exception as e:
            print(f"[M4-GNN] Could not load GNN projector: {e}")

    def load_attention_weights(self, attentions: np.ndarray):
        self._attentions = attentions.flatten()

    def _encode_query(self, query: str) -> Optional[np.ndarray]:
        if self._embed_model is None:
            try:
                from FlagEmbedding import BGEM3FlagModel
                from src.config import settings
                self._embed_model = BGEM3FlagModel(settings.bge_model_name, use_fp16=True)
            except Exception:
                return None

        output = self._embed_model.encode(
            query, return_dense=True, return_sparse=False, return_colbert_vecs=False,
        )
        vecs = np.array(output["dense_vecs"])
        raw = vecs if vecs.ndim == 1 else vecs[0]   # (input_dim,)  e.g. 1024

        # Project to GNN output space (128-dim) via trained fc1 → fc2 layers
        if self._gnn_model is not None:
            with torch.no_grad():
                t = torch.tensor(raw, dtype=torch.float32).unsqueeze(0)  # (1, input_dim)
                h = self._gnn_model.relu(self._gnn_model.fc1(t))
                h = self._gnn_model.layer_norm1(h)
                h = self._gnn_model.relu(self._gnn_model.fc2(h))
                h = self._gnn_model.layer_norm2(h)
                raw = h.squeeze(0).numpy()   # (128,)

        return raw

    def _extract_query_entities(self, query: str) -> dict:
        return {
            "technique_ids": re.findall(r"T\d{4}(?:\.\d{3})?", query),
            "cve_ids": re.findall(r"CVE-\d{4}-\d+", query, re.IGNORECASE),
        }

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K_DEFAULT,
        alpha: float = QUERY_ALPHA,
        report_boost: bool = True,
    ) -> list[dict]:
        """
        Retrieve top-k nodes by combined GNN attention + cosine similarity.
        """
        if not self._loaded or self._embeddings is None:
            print("[M4-GNN] Retriever not loaded. Returning empty results.")
            return []

        query_vec = self._encode_query(query)
        if query_vec is None:
            print("[M4-GNN] Query encoding failed. Returning empty results.")
            return []

        # Semantic similarity: query vs all GNN embeddings
        cos_sims = _cosine_batch(query_vec, self._embeddings)   # (N,)

        # Attention weights (normalized)
        attn = self._attentions
        attn_norm = (attn - attn.min()) / (attn.max() - attn.min() + 1e-10)

        # Combined score
        scores = alpha * attn_norm + (1 - alpha) * cos_sims

        # Report node bonus (for report-sourced nodes)
        if report_boost:
            for idx, meta in enumerate(self._node_metadata):
                if meta.get("source") == "REPORT_NLP":
                    scores[idx] += REPORT_NODE_BONUS

        # Boost seed nodes that match query entities
        entities = self._extract_query_entities(query)
        for idx, meta in enumerate(self._node_metadata):
            mid = meta.get("mitre_id", "")
            if mid in entities["technique_ids"] or mid in entities["cve_ids"]:
                scores[idx] = min(1.0, scores[idx] + 0.15)   # seed boost

        # Top-k ranking
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            meta = self._node_metadata[idx]
            score = float(scores[idx])
            if score < 0.05:
                break
            results.append({
                "id": f"gnn_{idx}",
                "score": round(score, 4),
                "channel": "gnn",
                "rank": rank + 1,
                "metadata": {
                    "node_type": meta.get("label", "Unknown"),
                    "name": meta.get("name", ""),
                    "mitre_id": meta.get("mitre_id", ""),
                    "community_id": meta.get("community_id"),
                    "description": meta.get("description", ""),
                    "text": (
                        f"[{meta.get('label','?')}] {meta.get('name','')} "
                        f"{'['+meta['mitre_id']+']' if meta.get('mitre_id') else ''}: "
                        f"{(meta.get('description') or '')[:200]}"
                    ).strip(),
                    "text_preview": f"[{meta.get('label','?')}] {meta.get('name','')}",
                    "source": "GNN",
                    "gnn_score": round(score, 4),
                    "attn_weight": round(float(attn_norm[idx]), 4),
                    "cos_sim": round(float(cos_sims[idx]), 4),
                },
            })

        print(f"[M4-GNN] Retrieved {len(results)} nodes for query")
        return results

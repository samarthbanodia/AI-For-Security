"""
Module 4 - GNN Graph Loader
==============================
Exports the combined Neo4j knowledge graph into PyTorch tensors
for GNN training and inference.

Output:
  - node_features: (N, embed_dim) float32 tensor  [BGE-M3 or MiniLM embeddings]
  - edge_index:    (2, E) int64 tensor             [COO format]
  - edge_weights:  (E,) float32 tensor             [per edge type weights]
  - edge_types:    list[str] of length E           [raw edge type names]
  - node_id_map:   dict[str, int]                  [node_key -> index]
  - node_metadata: list[dict]                      [label, name, mitre_id per node]

Node embedding:
  1. Try to load from Pinecone (already computed for indexed nodes)
  2. Fallback: compute fresh with BGE-M3 from node text
"""

from __future__ import annotations
import numpy as np
import torch
import json
from collections import defaultdict

from src.graph.neo4j_client import Neo4jClient
from src.module4_retrieval.gnn.model import EDGE_TYPE_WEIGHTS, DEFAULT_EDGE_WEIGHT

# Node types to include in GNN graph
GNN_NODE_LABELS = [
    "Technique", "ThreatActor", "Malware", "Tool", "Mitigation",
    "Campaign", "AttackCampaign", "Target", "Vulnerability", "Indicator",
    "Tactic", "IntrusionSet", "CAPEC",
]

# Edge types to include
GNN_EDGE_TYPES = list(EDGE_TYPE_WEIGHTS.keys())


class GNNGraphLoader:

    def __init__(self, client: Neo4jClient):
        self.client = client
        self._embed_model = None

    def _load_embed_model(self):
        try:
            from FlagEmbedding import BGEM3FlagModel
            from src.config import settings
            self._embed_model = BGEM3FlagModel(settings.bge_model_name, use_fp16=True)
            print("[M4-GNN] BGE-M3 embedding model loaded")
        except Exception as e:
            print(f"[M4-GNN] Warning: BGE-M3 unavailable ({e}), using random init")

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        if self._embed_model is None:
            self._load_embed_model()
        if self._embed_model is None:
            # Random fallback
            return np.random.randn(len(texts), 384).astype(np.float32)
        output = self._embed_model.encode(
            texts, return_dense=True, return_sparse=False,
            return_colbert_vecs=False, batch_size=32,
        )
        return np.array(output["dense_vecs"], dtype=np.float32)

    def _node_to_text(self, node: dict) -> str:
        label = node.get("label", "")
        name = node.get("name", "")
        desc = (node.get("description") or "")[:200]
        mid = node.get("mitre_id", "")
        return f"{label}: {name} {f'[{mid}]' if mid else ''} {desc}".strip()

    def load_graph(self) -> dict:
        """
        Load all nodes and edges from Neo4j and build GNN tensors.

        Returns a dict with:
          node_features, edge_index, edge_weights, edge_types,
          node_id_map, node_metadata, num_nodes, num_edges
        """
        print("[M4-GNN] Loading graph from Neo4j...")

        # ── Load nodes ────────────────────────────────────────────────────────
        nodes = self.client.run(
            f"MATCH (n) WHERE any(l IN labels(n) WHERE l IN {json.dumps(GNN_NODE_LABELS)}) "
            f"RETURN elementId(n) as eid, labels(n)[0] as label, "
            f"coalesce(n.name, n.value, n.mitre_id) as name, "
            f"n.mitre_id as mitre_id, n.description as description, "
            f"n.community_id as community_id "
            f"LIMIT 50000"
        )
        if not nodes:
            print("[M4-GNN] No nodes found!")
            return {}

        node_id_map: dict[str, int] = {}
        node_metadata: list[dict] = []
        eid_to_idx: dict[str, int] = {}

        for idx, node in enumerate(nodes):
            eid = node["eid"]
            label = node.get("label", "Unknown")
            name = node.get("name", eid)
            node_key = f"{label}::{name}"
            eid_to_idx[eid] = idx
            node_id_map[node_key] = idx
            node_metadata.append({
                "idx": idx,
                "label": label,
                "name": name,
                "mitre_id": node.get("mitre_id", ""),
                "community_id": node.get("community_id"),
                "description": node.get("description", ""),
            })

        print(f"[M4-GNN] {len(nodes)} nodes loaded")

        # ── Compute node embeddings ───────────────────────────────────────────
        texts = [self._node_to_text(m) for m in node_metadata]
        print(f"[M4-GNN] Computing embeddings for {len(texts)} nodes...")
        embeds = self._embed_texts(texts)   # (N, 384)

        # ── Load edges ────────────────────────────────────────────────────────
        edges = self.client.run(
            f"MATCH (a)-[r]->(b) "
            f"WHERE type(r) IN {json.dumps(GNN_EDGE_TYPES)} "
            f"AND any(l IN labels(a) WHERE l IN {json.dumps(GNN_NODE_LABELS)}) "
            f"AND any(l IN labels(b) WHERE l IN {json.dumps(GNN_NODE_LABELS)}) "
            f"RETURN elementId(a) as a_eid, elementId(b) as b_eid, "
            f"type(r) as rel_type, coalesce(r.confidence, 0.9) as conf "
            f"LIMIT 500000"
        )
        print(f"[M4-GNN] {len(edges)} edges loaded")

        src_list, dst_list, edge_types, edge_weights = [], [], [], []
        for edge in edges:
            a_idx = eid_to_idx.get(edge["a_eid"])
            b_idx = eid_to_idx.get(edge["b_eid"])
            if a_idx is None or b_idx is None:
                continue
            rel_type = edge["rel_type"]
            base_weight = EDGE_TYPE_WEIGHTS.get(rel_type, DEFAULT_EDGE_WEIGHT)
            conf = float(edge.get("conf") or 0.9)
            weight = base_weight * conf
            src_list.append(a_idx)
            dst_list.append(b_idx)
            edge_types.append(rel_type)
            edge_weights.append(weight)
            # Add reverse edge for undirected message passing
            src_list.append(b_idx)
            dst_list.append(a_idx)
            edge_types.append(rel_type)
            edge_weights.append(weight)

        node_features = torch.tensor(embeds, dtype=torch.float32)
        edge_index = torch.tensor(
            [src_list, dst_list], dtype=torch.long
        ) if src_list else torch.zeros((2, 0), dtype=torch.long)
        edge_weight_tensor = torch.tensor(edge_weights, dtype=torch.float32) if edge_weights else torch.zeros(0)

        print(
            f"[M4-GNN] Graph ready: {node_features.shape[0]} nodes, "
            f"{edge_index.shape[1]} edges (bidirectional), "
            f"feature_dim={node_features.shape[1]}"
        )

        return {
            "node_features": node_features,
            "edge_index": edge_index,
            "edge_weights": edge_weight_tensor,
            "edge_types": edge_types,
            "node_id_map": node_id_map,
            "node_metadata": node_metadata,
            "num_nodes": len(node_metadata),
            "num_edges": len(edge_types) // 2,   # original (non-reversed)
        }

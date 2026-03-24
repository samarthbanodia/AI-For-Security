"""
Module 4 - GNN Model
=====================
Extended DualGraphGNN for the combined MITRE + Report knowledge graph.

Architecture (based on CtiErRe + viyer repo DualGraphGNN):
  Input:  Node feature matrix X ∈ ℝ^(N × embed_dim)   [BGE-M3 or MiniLM embeddings]
          Edge index E ∈ ℤ^(2 × |E|)                   [COO sparse adjacency]
          Edge type vector T ∈ ℤ^(|E|)                 [relationship type IDs]

  Layer 1: FC(embed_dim → 256) + ReLU + Dropout(0.2)
           + 2-round message passing with edge-type weighting:
               h_v ← α·h_v + (1-α)·(Σ_{u∈N(v)} w_{vu} · h_u / |N(v)|)

  Layer 2: FC(256 → 128) + ReLU

  Attention: FC(128→64) + ReLU + FC(64→1) + Sigmoid → α_v ∈ (0,1) per node

  Output:  enhanced_embeddings ∈ ℝ^(N × 128)
           attention_weights   ∈ ℝ^(N × 1)

Edge type weights:
  High-confidence MITRE edges (USES, MITIGATES): 1.0
  Cross-graph bridge edges (SAME_AS, MAPS_TO, OBSERVED_USING): 0.8
  Report-sourced edges (CONDUCTED, DEPLOYED, TARGETS): 0.7
  Structural edges (BELONGS_TO, HAS_SUBTECHNIQUE): 0.6
"""

import torch
import torch.nn as nn
from typing import Tuple


# Edge type weight mapping
EDGE_TYPE_WEIGHTS = {
    "USES":                 1.0,
    "MITIGATES":            1.0,
    "BELONGS_TO":           0.6,
    "HAS_SUBTECHNIQUE":     0.6,
    "ATTRIBUTED_TO":        0.85,
    "SAME_AS":              0.8,
    "MAPS_TO":              0.8,
    "OBSERVED_USING":       0.8,
    "ATTACK_CHAIN":         0.75,
    "CONDUCTED":            0.7,
    "DEPLOYED":             0.7,
    "TARGETS":              0.7,
    "EXPLOITS_TECHNIQUE":   0.85,
    "ASSOCIATED_WITH":      0.5,
    "CROSS_REF":            0.7,
}
DEFAULT_EDGE_WEIGHT = 0.5


class DualGraphGNN(nn.Module):
    """
    2-layer GCN with edge-type-weighted message passing and node attention.
    Works on the combined MITRE + Report CTI knowledge graph.
    """

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 256,
        output_dim: int = 128,
        dropout: float = 0.2,
        agg_steps: int = 2,
        own_weight: float = 0.7,
    ):
        super().__init__()
        self.own_weight = own_weight
        self.agg_steps = agg_steps

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)
        self.attention = nn.Sequential(
            nn.Linear(output_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(output_dim)

    def _message_pass(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Weighted mean-aggregation message passing."""
        N = h.shape[0]
        if edge_index.shape[1] == 0:
            return h

        src, dst = edge_index

        for _ in range(self.agg_steps):
            if edge_weights is not None:
                # Weighted messages
                msgs = h[src] * edge_weights.unsqueeze(1)
            else:
                msgs = h[src]

            agg = torch.zeros_like(h)
            agg.scatter_add_(0, dst.unsqueeze(1).expand(-1, h.shape[1]), msgs)

            if edge_weights is not None:
                # Weighted degree
                w_agg = torch.zeros(N, device=h.device)
                w_agg.scatter_add_(0, dst, edge_weights)
                deg = w_agg.clamp(min=1e-6).unsqueeze(1)
            else:
                deg = torch.bincount(dst, minlength=N).float().clamp(min=1).unsqueeze(1)

            h = self.own_weight * h + (1 - self.own_weight) * (agg / deg)

        return h

    def forward(
        self,
        x: torch.Tensor,           # (N, input_dim)
        edge_index: torch.Tensor,  # (2, E)
        edge_weights: torch.Tensor | None = None,  # (E,) float weights per edge
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          enhanced_embeddings: (N, output_dim)
          attention_weights:   (N, 1)
        """
        # Layer 1
        h = self.relu(self.fc1(x))
        h = self.dropout(h)
        h = self._message_pass(h, edge_index, edge_weights)
        h = self.layer_norm1(h)

        # Layer 2
        h = self.relu(self.fc2(h))
        h = self._message_pass(h, edge_index, edge_weights)
        h = self.layer_norm2(h)

        # Attention head
        attn = self.attention(h)  # (N, 1)

        return h, attn


class LinkPredictionHead(nn.Module):
    """
    Bilinear decoder for self-supervised link prediction training.
    Given two node embeddings, predicts edge existence.
    """

    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.bilinear = nn.Bilinear(embed_dim, embed_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, h_src: torch.Tensor, h_dst: torch.Tensor) -> torch.Tensor:
        return self.sigmoid(self.bilinear(h_src, h_dst)).squeeze(-1)


def build_edge_weight_tensor(
    edge_types: list[str],
    device: torch.device,
) -> torch.Tensor:
    weights = [EDGE_TYPE_WEIGHTS.get(t, DEFAULT_EDGE_WEIGHT) for t in edge_types]
    return torch.tensor(weights, dtype=torch.float32, device=device)

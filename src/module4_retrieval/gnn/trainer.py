"""
Module 4 - GNN Trainer
========================
Self-supervised link prediction training for DualGraphGNN.

Training objective:
  Given (u, v) = existing edge (positive),
        (u, w) = random non-edge (negative)
  Maximize P(edge | u,v) and minimize P(edge | u,w)
  using Binary Cross-Entropy loss.

Training produces node embeddings that:
  1. Capture structural importance (via message passing + attention)
  2. Encode semantic similarity (initialized from BGE-M3)
  3. Can distinguish connected vs. unconnected node pairs

Saved artifacts:
  - gnn_model.pt:      trained model weights
  - gnn_embeddings.npy: final node embeddings (N, 128)
  - gnn_metadata.json:  node_id_map + node_metadata
"""

from __future__ import annotations
import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from src.module4_retrieval.gnn.model import DualGraphGNN, LinkPredictionHead, build_edge_weight_tensor


GNN_SAVE_DIR = "data/gnn"
MODEL_PATH = os.path.join(GNN_SAVE_DIR, "gnn_model.pt")
EMBEDS_PATH = os.path.join(GNN_SAVE_DIR, "gnn_embeddings.npy")
ATTN_PATH = os.path.join(GNN_SAVE_DIR, "gnn_attentions.npy")
META_PATH = os.path.join(GNN_SAVE_DIR, "gnn_metadata.json")


class LinkPredictionDataset(Dataset):
    """Generates positive + negative edge pairs for training."""

    def __init__(
        self,
        edge_index: torch.Tensor,
        num_nodes: int,
        neg_ratio: int = 2,
        seed: int = 42,
    ):
        self.edge_index = edge_index
        self.num_nodes = num_nodes
        self.neg_ratio = neg_ratio
        rng = np.random.default_rng(seed)

        # Positive edges (use half of edges to save memory)
        E = edge_index.shape[1]
        step = max(1, E // 10000)   # cap at 10k positive pairs
        self.pos_src = edge_index[0, ::step].numpy()
        self.pos_dst = edge_index[1, ::step].numpy()
        n_pos = len(self.pos_src)

        # Negative edges (random non-edges)
        n_neg = n_pos * neg_ratio
        neg_src = rng.integers(0, num_nodes, size=n_neg)
        neg_dst = rng.integers(0, num_nodes, size=n_neg)

        # Build edge set for fast lookup
        edge_set = set(zip(edge_index[0].tolist(), edge_index[1].tolist()))

        # Filter true non-edges
        valid_neg = [(s, d) for s, d in zip(neg_src, neg_dst)
                     if s != d and (s, d) not in edge_set]
        if len(valid_neg) < n_pos:
            valid_neg = [(rng.integers(num_nodes), rng.integers(num_nodes))
                        for _ in range(n_pos)]

        valid_neg = valid_neg[:n_pos]
        self.neg_src = np.array([v[0] for v in valid_neg])
        self.neg_dst = np.array([v[1] for v in valid_neg])

        self.srcs = np.concatenate([self.pos_src, self.neg_src])
        self.dsts = np.concatenate([self.pos_dst, self.neg_dst])
        self.labels = np.concatenate([
            np.ones(n_pos, dtype=np.float32),
            np.zeros(len(self.neg_src), dtype=np.float32),
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.srcs[idx], self.dsts[idx], self.labels[idx]


class GNNTrainer:

    def __init__(
        self,
        device: str = "auto",
        epochs: int = 30,
        lr: float = 1e-3,
        batch_size: int = 1024,
    ):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        print(f"[M4-GNN] Trainer using device: {self.device}")

    def train(self, graph_data: dict) -> tuple[np.ndarray, np.ndarray]:
        """
        Train GNN on the graph data.
        Returns (final_embeddings, attention_weights).
        """
        os.makedirs(GNN_SAVE_DIR, exist_ok=True)

        x = graph_data["node_features"].to(self.device)
        edge_index = graph_data["edge_index"].to(self.device)
        edge_weights = graph_data["edge_weights"].to(self.device)
        N = x.shape[0]
        input_dim = x.shape[1]

        if N == 0:
            print("[M4-GNN] No nodes to train on!")
            return np.array([]), np.array([])

        # Models
        gnn = DualGraphGNN(input_dim=input_dim).to(self.device)
        link_head = LinkPredictionHead(embed_dim=128).to(self.device)
        optimizer = optim.Adam(
            list(gnn.parameters()) + list(link_head.parameters()),
            lr=self.lr, weight_decay=1e-5,
        )
        criterion = nn.BCELoss()

        # Dataset
        dataset = LinkPredictionDataset(
            edge_index.cpu(), N, neg_ratio=2, seed=42
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=0)

        print(f"[M4-GNN] Training: {N} nodes, {edge_index.shape[1]} edges, "
              f"{len(dataset)} training pairs, {self.epochs} epochs")

        best_loss = float("inf")
        for epoch in range(self.epochs):
            gnn.train()
            link_head.train()
            total_loss = 0.0
            n_batches = 0

            # Accumulate all batch losses, then single backward per epoch
            # (avoids retain_graph=True which breaks with inplace LayerNorm ops)
            optimizer.zero_grad()
            h, attn = gnn(x, edge_index, edge_weights)

            batch_losses = []
            for src_batch, dst_batch, label_batch in loader:
                src_batch = src_batch.long().to(self.device)
                dst_batch = dst_batch.long().to(self.device)
                label_batch = label_batch.float().to(self.device)

                h_src = h[src_batch]
                h_dst = h[dst_batch]
                preds = link_head(h_src, h_dst)
                loss = criterion(preds, label_batch)
                batch_losses.append(loss)
                n_batches += 1

            epoch_loss = torch.stack(batch_losses).mean()
            epoch_loss.backward()
            torch.nn.utils.clip_grad_norm_(gnn.parameters(), 1.0)
            optimizer.step()

            total_loss = epoch_loss.item()

            avg_loss = total_loss  # already the mean across all batches
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1}/{self.epochs} | Loss: {avg_loss:.4f}")

            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(gnn.state_dict(), MODEL_PATH)

        # Final forward pass for embeddings
        gnn.eval()
        with torch.no_grad():
            final_h, final_attn = gnn(x, edge_index, edge_weights)

        embeddings = final_h.cpu().numpy()
        attentions = final_attn.cpu().numpy()

        # Save artifacts
        np.save(EMBEDS_PATH, embeddings)
        np.save(ATTN_PATH, attentions)   # persist so retriever loads real weights on cold start
        with open(META_PATH, "w") as f:
            json.dump({
                "node_id_map": graph_data["node_id_map"],
                "node_metadata": graph_data["node_metadata"],
                "num_nodes": N,
                "embed_dim": embeddings.shape[1],
                "input_dim": input_dim,   # needed by retriever for query projection
            }, f, indent=2)

        print(f"[M4-GNN] Training complete. Best loss: {best_loss:.4f}")
        print(f"[M4-GNN] Saved: {MODEL_PATH}, {EMBEDS_PATH}, {META_PATH}")
        return embeddings, attentions

    @staticmethod
    def load_embeddings() -> tuple[np.ndarray, dict]:
        """Load saved embeddings, attention weights, and metadata."""
        if not os.path.exists(EMBEDS_PATH) or not os.path.exists(META_PATH):
            raise FileNotFoundError(
                f"GNN embeddings not found. Run training first: {EMBEDS_PATH}"
            )
        embeddings = np.load(EMBEDS_PATH)
        with open(META_PATH) as f:
            metadata = json.load(f)
        # Load persisted attention weights if available
        if os.path.exists(ATTN_PATH):
            metadata["attention_weights"] = np.load(ATTN_PATH)
        return embeddings, metadata

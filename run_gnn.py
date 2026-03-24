"""
GNN Pipeline — Standalone Script
==================================
Trains a Graph Neural Network on the CTI knowledge graph and uses the learned
structural embeddings to retrieve relevant nodes + generate CTI answers.

WHAT HAPPENS INTERNALLY (fully transparent):

  TRAINING:
  1. Export full Neo4j graph → PyTorch tensors
       - Node features   : BGE-M3 embeddings (1024-dim) per node
       - Edge index       : COO sparse adjacency (src, dst)
       - Edge weights     : per relationship type (USES=1.0, SAME_AS=0.8, ...)
  2. Build DualGraphGNN:
       FC(1024→256) + ReLU + Dropout(0.2)
       → 2-round weighted message passing (scatter_add aggregation)
       → LayerNorm(256)
       → FC(256→128) + ReLU
       → LayerNorm(128)
       → Attention head: FC(128→64) → FC(64→1) → Sigmoid
  3. Self-supervised link prediction training:
       Positive pairs : sampled real edges
       Negative pairs : random non-edges (2× ratio)
       Loss           : Binary Cross-Entropy on link scores
       Optimizer      : Adam (lr=1e-3, weight_decay=1e-5)
       Single backward pass per epoch (accumulate all batch losses)
  4. Save: gnn_model.pt, gnn_embeddings.npy (N×128), gnn_metadata.json

  RETRIEVAL (per query):
  1. Encode query with BGE-M3 (1024-dim)
  2. Project through trained fc1→ln1→fc2→ln2 → 128-dim query vector
  3. score(node) = 0.45 × attention_weight(node)
                 + 0.55 × cosine_sim(gnn_embed(node), query_vec)
  4. Seed boost (+0.15) for nodes matching T-IDs or CVE-IDs in query
  5. Report node boost (+0.08) for REPORT_NLP sourced nodes
  6. Top-k nodes assembled into context → GPT-4o answer generation

PREREQUISITE: Modules 1-3 must be run first (Neo4j graph must be populated).

Usage:
  # Train the GNN (first time or after graph changes):
  python run_gnn.py --train

  # Force retrain (overwrite existing model):
  python run_gnn.py --train --force-retrain

  # Query with trained embeddings:
  python run_gnn.py --query "What techniques does APT36 use?"

  # Show GNN model info + graph stats:
  python run_gnn.py --info

  # Batch queries from file:
  python run_gnn.py --query-file queries.txt

  # Save answer to JSON:
  python run_gnn.py --query "..." --output results/gnn_answer.json
"""

import argparse
import json
import os
import sys
import time


# ── Pretty print helpers ──────────────────────────────────────────────────────

def section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")

def info(msg: str):
    print(f"  • {msg}")

def warn(msg: str):
    print(f"  [!] {msg}")

def print_answer(result: dict):
    print(f"\n{'─'*70}")
    print(f"QUERY: {result['query']}")
    print(f"{'─'*70}")

    answer = result.get("answer", {})
    if isinstance(answer, dict):
        summary = answer.get("summary", "")
        if summary:
            print(f"\n{summary}\n")

        ttps = answer.get("ttp_analysis", [])
        if ttps:
            print(f"TECHNIQUES ({len(ttps)} found):")
            for t in ttps[:10]:
                tid  = t.get("technique_id", "")
                name = t.get("name", "")
                tac  = t.get("tactic", "")
                evid = t.get("evidence", "")[:120]
                print(f"  {tid:12s} {name:35s} [{tac}]")
                if evid:
                    print(f"             {evid}")

        findings = answer.get("key_findings", [])
        if findings:
            print(f"\nKEY FINDINGS:")
            for f in findings[:5]:
                print(f"  • {f.get('finding','')}")

        mitigations = answer.get("mitigations", [])
        if mitigations:
            print(f"\nMITIGATIONS:")
            for m in mitigations[:5]:
                print(f"  {m.get('mitre_id',''):8s} [{m.get('priority','').upper():6s}] "
                      f"{m.get('name','')} — {m.get('rationale','')[:100]}")
    else:
        print(answer)

    conf = result.get("confidence", {})
    meta = result.get("retrieval_metadata", {})
    print(f"\n{'─'*70}")
    print(f"Confidence : {conf.get('overall', 0):.3f}  ({conf.get('label', '')})")
    print(f"Retrieved  : {meta.get('gnn_count',0)} nodes")
    if meta.get("top_scores"):
        scores_str = "  ".join(f"{s:.3f}" for s in meta["top_scores"])
        print(f"Top scores : {scores_str}")
    print(f"Latency    : {result.get('latency_ms',0)}ms")
    print(f"Run ID     : {result.get('run_id','')}")


def print_info(pipeline):
    """Print GNN model and graph statistics."""
    section("GNN MODEL INFO")

    r = pipeline.retriever
    if not r._loaded:
        warn("No trained embeddings found. Run: python run_gnn.py --train")
        return

    import numpy as np
    emb = r._embeddings
    print(f"""
  Embeddings
    Nodes         : {emb.shape[0]}
    Embedding dim : {emb.shape[1]}
    Norm range    : [{np.linalg.norm(emb, axis=1).min():.3f}, {np.linalg.norm(emb, axis=1).max():.3f}]

  GNN Architecture (DualGraphGNN)
    Input dim     : {r._gnn_input_dim}  (BGE-M3 1024-dim features)
    Layer 1       : FC({r._gnn_input_dim}→256) + ReLU + Dropout(0.2)
    Message pass  : 2 rounds, weighted scatter_add aggregation
    LayerNorm 1   : LN(256)
    Layer 2       : FC(256→128) + ReLU
    LayerNorm 2   : LN(128)
    Output        : 128-dim node embeddings
    Attention     : FC(128→64) → FC(64→1) → Sigmoid

  Query projection
    BGE-M3 (1024-dim) → fc1 → ln1 → fc2 → ln2 → 128-dim
    Cosine similarity against all {emb.shape[0]} node embeddings

  Scoring formula
    score(node) = 0.45 × attn_weight(node) + 0.55 × cosine_sim(query, node)
    + 0.15 seed boost for T-ID / CVE-ID matches
    + 0.08 report boost for REPORT_NLP sourced nodes
    """)

    # Node type distribution
    from collections import Counter
    label_counts = Counter(m.get("label", "Unknown") for m in r._node_metadata)
    print("  Node type distribution:")
    for label, cnt in sorted(label_counts.items(), key=lambda x: -x[1]):
        bar = "#" * min(30, int(cnt / max(label_counts.values()) * 30))
        print(f"    {label:20s} {cnt:5d}  {bar}")

    # Artifacts
    from src.module4_retrieval.gnn.trainer import MODEL_PATH, EMBEDS_PATH, META_PATH
    print(f"""
  Saved artifacts
    Model weights  : {MODEL_PATH}
    Embeddings     : {EMBEDS_PATH}
    Metadata       : {META_PATH}
    """)


# ── Training ──────────────────────────────────────────────────────────────────

def run_training(pipeline, force: bool = False):
    section("GNN TRAINING")
    print("""
  Training process:
  ① Export Neo4j graph → node feature matrix (BGE-M3) + edge tensors
  ② Build DualGraphGNN (2-layer GCN + attention)
  ③ Generate positive (real edges) + negative (random non-edges) pairs
  ④ Train with BCELoss — single backward per epoch (accumulated batches)
  ⑤ Clip gradients (max norm 1.0) with Adam optimizer
  ⑥ Save best model checkpoint + final embeddings (N×128) + metadata
    """)
    pipeline.train(force_retrain=force)


# ── Query ─────────────────────────────────────────────────────────────────────

def run_query(pipeline, query: str, output_path: str | None = None):
    section("GNN QUERY")
    print("""
  Retrieval internals:
  ① BGE-M3 encodes query → 1024-dim vector
  ② Projection: fc1→ln1→fc2→ln2 → 128-dim (matches stored embeddings)
  ③ Cosine similarity over all 128-dim node embeddings
  ④ Combined score: α×attention + (1-α)×cosine  [α=0.45]
  ⑤ Seed/report boosts applied
  ⑥ Top-k nodes → context assembly → GPT-4o answer
    """)

    result = pipeline.query(query)
    print_answer(result)

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str)
        info(f"Saved to {output_path}")

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="GNN Pipeline — CTI Knowledge Graph",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--train", action="store_true",
                        help="Train GNN on the Neo4j graph")
    parser.add_argument("--force-retrain", action="store_true",
                        help="Force retrain even if embeddings already exist")
    parser.add_argument("--query", default=None,
                        help="Natural language CTI query")
    parser.add_argument("--query-file", default=None,
                        help="Text file with one query per line")
    parser.add_argument("--info", action="store_true",
                        help="Show GNN model info and graph statistics")
    parser.add_argument("--output", default=None,
                        help="Save JSON answer(s) to this path")
    args = parser.parse_args()

    if not any([args.train, args.force_retrain, args.query, args.query_file, args.info]):
        parser.print_help()
        print("\n  Example: python run_gnn.py --train")
        print("           python run_gnn.py --query \"What malware does SideCopy deploy?\"")
        sys.exit(0)

    section("GNN PIPELINE  —  CTI Knowledge Graph")
    print("""
  Model stack:
    • Graph DB   : Neo4j (bolt://localhost:7687)
    • GNN        : DualGraphGNN — 2-layer GCN + attention + LayerNorm
    • Node feats : BGE-M3 (BAAI/bge-m3, 1024-dim) from graph_loader
    • GNN output : 128-dim embeddings per node
    • Training   : Self-supervised link prediction (BCELoss, Adam)
    • LLM        : gpt-4o-2024-11-20  (answer generation only)
    """)

    print("  Loading pipeline...", flush=True)
    from src.module4_retrieval.gnn.pipeline import GNNPipeline
    pipeline = GNNPipeline()

    try:
        if args.train or args.force_retrain:
            run_training(pipeline, force=args.force_retrain)

        if args.info:
            print_info(pipeline)

        if args.query:
            run_query(pipeline, args.query, output_path=args.output)

        if args.query_file:
            if not os.path.exists(args.query_file):
                warn(f"Query file not found: {args.query_file}")
            else:
                with open(args.query_file, encoding="utf-8") as f:
                    queries = [l.strip() for l in f if l.strip() and not l.startswith("#")]
                section(f"BATCH MODE — {len(queries)} queries from {args.query_file}")
                all_results = []
                for i, q in enumerate(queries, 1):
                    print(f"\n{'─'*70}")
                    print(f"  Query {i}/{len(queries)}: {q}")
                    r = run_query(pipeline, q)
                    all_results.append(r)
                    time.sleep(0.5)

                if args.output:
                    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
                    with open(args.output, "w", encoding="utf-8") as f:
                        json.dump(all_results, f, indent=2, default=str)
                    info(f"All {len(all_results)} answers saved to {args.output}")

    finally:
        pipeline.close()


if __name__ == "__main__":
    main()

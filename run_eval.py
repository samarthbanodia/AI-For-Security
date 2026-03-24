"""
Evaluation Suite — Standalone Script
======================================
Runs the full 3-tier evaluation framework comparing GraphRAG vs GNN vs Baseline.

EVALUATION TIERS (fully transparent):

  ┌─────────────────────────────────────────────────────────────────────────┐
  │ MINE1 — Knowledge Graph Completion                                      │
  │   Tests whether the KG actually encodes correct relationships.          │
  │   Method: hold out real edges, rank correct target among all negatives  │
  │   Metrics: MRR (Mean Reciprocal Rank), Hits@1, Hits@5, Hits@10         │
  │   Tests:                                                                │
  │     • ThreatActor USES Technique  (MITRE ground truth)                 │
  │     • Malware USES Technique      (MITRE ground truth)                 │
  │     • Mitigation MITIGATES Technique                                   │
  │     • Vulnerability MAPS_TO Technique  (Module 3 cross-graph bridge)   │
  │     • ThreatActor SAME_AS ThreatActor  (Module 3 entity resolution)    │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ MINE2 — Retrieval Quality Comparison                                    │
  │   Compares retrieved documents against ground-truth relevant set.       │
  │   Metrics: P@K, R@K, NDCG@K, MAP, MRR  (K = 5, 10, 20)               │
  │   Retrievers compared:                                                  │
  │     • GraphRAG-Hybrid  (local k-hop + global community + dense+sparse) │
  │     • GNN              (structural embedding cosine + attention)        │
  │     • Baseline-Graph   (vanilla Cypher graph retrieval)                │
  │   Queries: 15 hardcoded across FACTUAL / REASONING / ANALYTICAL tiers │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ LLM Judge — Answer Quality (GPT-4o as judge)                           │
  │   GPT-4o scores each generated answer on 5 dimensions (1-5 scale):     │
  │     R = Relevance      (does it answer the query?)                     │
  │     F = Faithfulness   (are claims supported by retrieved context?)    │
  │     C = Completeness   (does it cover all important aspects?)          │
  │     A = Accuracy       (are TTPs, CVEs, actor names correct?)          │
  │     U = Usefulness     (actionable for a SOC analyst?)                 │
  │   + Head-to-head comparison: GraphRAG vs GNN on each query            │
  └─────────────────────────────────────────────────────────────────────────┘

QUERY TIERS:
  FACTUAL    (5 queries)  — Direct lookups: "What does APT36 use?"
  REASONING  (5 queries)  — Multi-hop: "What CVEs were exploited in Pahalgam?"
  ANALYTICAL (5 queries)  — Complex: "Compare APT36 vs Chinese APT techniques"

PREREQUISITE: Modules 1-4 must be run first (graph + retrieval pipelines ready).

Usage:
  # Run everything (MINE1 + MINE2 + LLM Judge):
  python run_eval.py --all

  # Individual tiers:
  python run_eval.py --mine1
  python run_eval.py --mine2
  python run_eval.py --judge

  # Combinations:
  python run_eval.py --mine1 --mine2
  python run_eval.py --mine2 --judge

  # Filter LLM judge by query tier:
  python run_eval.py --judge --tiers FACTUAL REASONING

  # Control MINE1 sample size (default 200):
  python run_eval.py --mine1 --mine1-samples 100

  # Save results to custom path:
  python run_eval.py --all --output data/eval/my_run.json

  # Print results from a previous run:
  python run_eval.py --print-results data/eval/results.json
"""

import argparse
import json
import os
import sys


# ── Pretty print helpers ──────────────────────────────────────────────────────

def section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")

def info(msg: str):
    print(f"  • {msg}")

def warn(msg: str):
    print(f"  ⚠  {msg}")

def bar(value: float, max_val: float = 1.0, width: int = 20) -> str:
    filled = int(value / max(max_val, 1e-9) * width)
    return "█" * filled + "░" * (width - filled)


# ── Results printing ──────────────────────────────────────────────────────────

def print_mine1(results: dict):
    section("MINE1 RESULTS — Knowledge Graph Completion")
    print("""
  Interpretation:
    MRR  = Mean Reciprocal Rank  (higher = correct answer ranked earlier)
    H@1  = % of queries where correct is ranked #1
    H@10 = % of queries where correct is in top 10
    """)

    for eval_type, type_results in results.items():
        print(f"  [{eval_type.upper()}]")
        for rel, metrics in type_results.items():
            if not isinstance(metrics, dict):
                continue
            mrr    = metrics.get("mrr", 0)
            h1     = metrics.get("hits@1", 0)
            h5     = metrics.get("hits@5", 0)
            h10    = metrics.get("hits@10", 0)
            n      = metrics.get("num_evaluated", 0)
            mrank  = metrics.get("mean_rank", 0)
            print(f"\n    {rel}")
            print(f"      MRR     : {mrr:.4f}  {bar(mrr)}")
            print(f"      Hits@1  : {h1:.4f}  {bar(h1)}")
            print(f"      Hits@5  : {h5:.4f}  {bar(h5)}")
            print(f"      Hits@10 : {h10:.4f}  {bar(h10)}")
            print(f"      Samples : {n}   Mean rank: {mrank:.1f}")


def print_mine2(results: dict):
    section("MINE2 RESULTS — Retrieval Quality Comparison")
    print("""
  Interpretation:
    P@K    = Precision at K  (fraction of top-K that are relevant)
    NDCG@K = Normalized Discounted Cumulative Gain  (rank-aware precision)
    MAP    = Mean Average Precision  (area under precision-recall curve)
    MRR    = Mean Reciprocal Rank  (how early is the first relevant result?)

  Score range: 0.0 (worst) → 1.0 (perfect)
    """)

    # Comparison table
    headers = ["Retriever", "P@5", "P@10", "NDCG@5", "NDCG@10", "MAP", "MRR"]
    rows = []
    for name, r in results.items():
        if not isinstance(r, dict) or "aggregate" not in r:
            continue
        agg = r["aggregate"]
        rows.append([
            name,
            f"{agg.get('P@5', 0):.4f}",
            f"{agg.get('P@10', 0):.4f}",
            f"{agg.get('NDCG@5', 0):.4f}",
            f"{agg.get('NDCG@10', 0):.4f}",
            f"{agg.get('MAP', 0):.4f}",
            f"{agg.get('MRR', 0):.4f}",
        ])

    if rows:
        col_w = [max(len(h), max(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
        header_line = "  " + "  ".join(h.ljust(col_w[i]) for i, h in enumerate(headers))
        print(header_line)
        print("  " + "─" * (sum(col_w) + 2 * len(col_w)))
        for row in rows:
            print("  " + "  ".join(v.ljust(col_w[i]) for i, v in enumerate(row)))

    # Per-tier breakdown
    print(f"\n  Per-tier breakdown (MAP | MRR):")
    print(f"  {'Retriever':<25} {'FACTUAL':>12} {'REASONING':>12} {'ANALYTICAL':>12}")
    print("  " + "─" * 65)
    for name, r in results.items():
        if not isinstance(r, dict) or "per_tier" not in r:
            continue
        tiers = r["per_tier"]
        f_map = tiers.get("FACTUAL", {}).get("MAP", 0)
        f_mrr = tiers.get("FACTUAL", {}).get("MRR", 0)
        r_map = tiers.get("REASONING", {}).get("MAP", 0)
        r_mrr = tiers.get("REASONING", {}).get("MRR", 0)
        a_map = tiers.get("ANALYTICAL", {}).get("MAP", 0)
        a_mrr = tiers.get("ANALYTICAL", {}).get("MRR", 0)
        print(f"  {name:<25} "
              f"{f_map:.3f}|{f_mrr:.3f}   "
              f"{r_map:.3f}|{r_mrr:.3f}   "
              f"{a_map:.3f}|{a_mrr:.3f}")

    # Per-query breakdown
    print(f"\n  Per-query detail:")
    print(f"  {'Query':8s} {'Tier':12s} {'Retriever':<22} {'P@10':>6} {'NDCG@10':>8} {'MRR':>6}")
    print("  " + "─" * 70)
    for name, r in results.items():
        if not isinstance(r, dict) or "per_query" not in r:
            continue
        for qr in r.get("per_query", []):
            print(f"  {qr.get('query_id',''):8s} {qr.get('tier',''):12s} "
                  f"{name:<22} "
                  f"{qr.get('P@10',0):6.3f} "
                  f"{qr.get('NDCG@10',0):8.3f} "
                  f"{qr.get('MRR',0):6.3f}")


def print_judge(results: dict):
    section("LLM JUDGE RESULTS — Answer Quality (GPT-4o as judge)")
    print("""
  Scoring dimensions (1–5 scale):
    R = Relevance    — does the answer address the query?
    F = Faithfulness — are claims grounded in retrieved context?
    C = Completeness — are all key aspects covered?
    A = Accuracy     — are TTPs, CVEs, names factually correct?
    U = Usefulness   — is it actionable for a SOC analyst?
    """)

    for pipeline_key in ["graphrag", "gnn"]:
        pr = results.get(pipeline_key, {})
        if not pr:
            continue
        agg  = pr.get("aggregate", {})
        name = pr.get("pipeline", pipeline_key)
        print(f"  [{name}]")
        dims = ["relevance", "faithfulness", "completeness", "accuracy", "usefulness", "overall"]
        for d in dims:
            val = agg.get(d, 0)
            print(f"    {d:15s}: {val:.3f}/5  {bar(val, 5.0)}")
        print(f"    {'tech_coverage':15s}: {agg.get('technique_coverage',0):.3f}")
        print(f"    {'actor_coverage':15s}: {agg.get('actor_coverage',0):.3f}")

        print(f"\n  Per-query scores [{name}]:")
        print(f"  {'QID':6s} {'Tier':12s} {'R':>4} {'F':>4} {'C':>4} {'A':>4} {'U':>4} "
              f"{'Overall':>8} {'Query preview'}")
        print("  " + "─" * 90)
        for qr in pr.get("per_query", []):
            # scores stored flat in qr (not nested under 'scores')
            q_preview = qr.get("query", "")[:40]
            print(f"  {qr.get('query_id',''):6s} {qr.get('tier',''):12s} "
                  f"{qr.get('relevance',0):4.1f} "
                  f"{qr.get('faithfulness',0):4.1f} "
                  f"{qr.get('completeness',0):4.1f} "
                  f"{qr.get('accuracy',0):4.1f} "
                  f"{qr.get('usefulness',0):4.1f} "
                  f"{qr.get('overall',0):8.2f} "
                  f"{q_preview}...")
        print()

    h2h = results.get("head_to_head", {})
    if h2h:
        a = h2h.get("pipeline_a", "GraphRAG")
        b = h2h.get("pipeline_b", "GNN")
        wa = h2h.get("wins_a", 0)
        wb = h2h.get("wins_b", 0)
        ties = h2h.get("ties", 0)
        total = wa + wb + ties
        section(f"HEAD-TO-HEAD: {a} vs {b}")
        print(f"""
  {a:<30}: {wa:3d} wins  ({wa/max(total,1)*100:.0f}%)  {bar(wa, total, 30)}
  {b:<30}: {wb:3d} wins  ({wb/max(total,1)*100:.0f}%)  {bar(wb, total, 30)}
  {'Ties':<30}: {ties:3d}
  Total queries : {total}
        """)


def print_full_summary(results: dict):
    section("EVALUATION SUMMARY")

    if "mine1" in results:
        print("\n  MINE1 — KG Completion (key numbers):")
        for eval_type, type_results in results["mine1"].items():
            for rel, metrics in type_results.items():
                if isinstance(metrics, dict) and metrics.get("num_evaluated", 0) > 0:
                    print(f"    {rel:40s} MRR={metrics.get('mrr',0):.4f}  "
                          f"H@10={metrics.get('hits@10',0):.4f}  "
                          f"n={metrics.get('num_evaluated',0)}")

    if "mine2" in results:
        print("\n  MINE2 — Retrieval Comparison:")
        print(f"  {'Retriever':<30} {'P@10':>6} {'NDCG@10':>8} {'MAP':>6} {'MRR':>6}")
        print("  " + "─" * 60)
        for name, r in results["mine2"].items():
            if isinstance(r, dict) and "aggregate" in r:
                agg = r["aggregate"]
                print(f"  {name:<30} "
                      f"{agg.get('P@10',0):6.4f} "
                      f"{agg.get('NDCG@10',0):8.4f} "
                      f"{agg.get('MAP',0):6.4f} "
                      f"{agg.get('MRR',0):6.4f}")

    if "llm_judge" in results:
        jres = results["llm_judge"]
        print("\n  LLM Judge — Answer Quality:")
        for pk in ["graphrag", "gnn"]:
            pr = jres.get(pk, {})
            if pr and "aggregate" in pr:
                agg  = pr["aggregate"]
                name = pr.get("pipeline", pk)
                print(f"  {name:<30} overall={agg.get('overall',0):.3f}/5  "
                      f"faithful={agg.get('faithfulness',0):.3f}  "
                      f"tech_cov={agg.get('technique_coverage',0):.3f}")
        h2h = jres.get("head_to_head", {})
        if h2h:
            print(f"\n  Head-to-Head: {h2h.get('pipeline_a')} wins {h2h.get('wins_a')}  |  "
                  f"{h2h.get('pipeline_b')} wins {h2h.get('wins_b')}  |  "
                  f"Ties {h2h.get('ties')}")

    print(f"\n  Timestamp : {results.get('timestamp','')}")
    print(f"  Queries   : {results.get('num_eval_queries', 15)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluation Suite — GraphRAG vs GNN vs Baseline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--all", action="store_true",
                        help="Run all evaluations (MINE1 + MINE2 + paper versions + LLM Judge)")
    parser.add_argument("--mine1", action="store_true",
                        help="Run MINE1 (ours): KG link prediction MRR/Hits@K")
    parser.add_argument("--mine2", action="store_true",
                        help="Run MINE2 (ours): retrieval P@K/NDCG/MAP/MRR")
    parser.add_argument("--mine1-paper", action="store_true",
                        help="Run MINE1 (paper arXiv 2502.09956): knowledge retention %%")
    parser.add_argument("--mine2-paper", action="store_true",
                        help="Run MINE2 (paper arXiv 2502.09956): RAG correctness %%")
    parser.add_argument("--judge", action="store_true",
                        help="Run LLM-as-Judge: answer quality evaluation")
    parser.add_argument("--tiers", nargs="+",
                        choices=["FACTUAL", "REASONING", "ANALYTICAL"],
                        help="Filter LLM judge by query tiers")
    parser.add_argument("--mine1-samples", type=int, default=200,
                        help="Number of edges to evaluate in MINE1-ours (default: 200)")
    parser.add_argument("--mine1-paper-samples", type=int, default=30,
                        help="Facts per relation type for MINE1-paper (default: 30)")
    parser.add_argument("--output", default="data/eval/results.json",
                        help="Path to save results JSON (default: data/eval/results.json)")
    parser.add_argument("--print-results", default=None,
                        help="Print results from an existing JSON file (no evaluation)")
    args = parser.parse_args()

    # Print existing results mode
    if args.print_results:
        if not os.path.exists(args.print_results):
            warn(f"File not found: {args.print_results}")
            sys.exit(1)
        with open(args.print_results, encoding="utf-8") as f:
            saved = json.load(f)
        if "mine1" in saved:
            print_mine1(saved["mine1"])
        if "mine2" in saved:
            print_mine2(saved["mine2"])
        if "llm_judge" in saved:
            print_judge(saved["llm_judge"])
        print_full_summary(saved)
        return

    run_mine1        = args.mine1 or args.all
    run_mine2        = args.mine2 or args.all
    run_mine1_paper  = args.mine1_paper or args.all
    run_mine2_paper  = args.mine2_paper or args.all
    run_judge        = args.judge or args.all

    if not any([run_mine1, run_mine2, run_mine1_paper, run_mine2_paper, run_judge]):
        parser.print_help()
        print("\n  Example: python run_eval.py --all")
        print("           python run_eval.py --mine2 --judge --tiers FACTUAL REASONING")
        sys.exit(0)

    section("EVALUATION SUITE  —  GraphRAG vs GNN vs Baseline")
    print(f"""
  Running:
    MINE1 paper (knowledge retention %) : {'YES' if run_mine1_paper else 'NO'}
    MINE2 paper (RAG correctness %)     : {'YES' if run_mine2_paper else 'NO'}
    MINE1 ours  (KG link prediction)    : {'YES' if run_mine1 else 'NO'}
    MINE2 ours  (retrieval P@K/NDCG)    : {'YES' if run_mine2 else 'NO'}
    LLM Judge   (5-dim answer quality)  : {'YES' if run_judge else 'NO'}
    {"Tiers filter : " + ', '.join(args.tiers) if args.tiers else ""}
    MINE1 samples        : {args.mine1_samples}
    MINE1-paper samples  : {args.mine1_paper_samples} per relation type
    Output               : {args.output}

  OpenAI API calls (approximate):
    MINE1-paper : ~{args.mine1_paper_samples * 5} calls (binary judge per fact)
    MINE2-paper : ~30 calls (binary judge per query × 2 pipelines)
    LLM Judge   : ~45 calls (5-dim judge per query × 2 pipelines + head-to-head)
    """)

    print("  Loading evaluation runner...", flush=True)
    from src.module5_eval.runner import EvaluationRunner
    runner = EvaluationRunner()

    try:
        results = runner.run_all(
            run_mine1=run_mine1,
            run_mine2=run_mine2,
            run_mine1_paper=run_mine1_paper,
            run_mine2_paper=run_mine2_paper,
            run_judge=run_judge,
            judge_tiers=args.tiers,
            mine1_samples=args.mine1_samples,
            mine1_paper_samples=args.mine1_paper_samples,
        )

        runner.save_results(results, args.output)

    finally:
        runner.close()


if __name__ == "__main__":
    main()

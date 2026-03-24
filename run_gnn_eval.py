"""
GNN Evaluation Pipeline — Standalone Script
=============================================
Focused evaluation of the GNN retrieval pipeline (Module 4b) in isolation.
Does NOT require GraphRAG to be set up.

What this runs:
  MINE2  — Retrieval quality metrics (P@K, NDCG@K, MAP, MRR) on 15 eval queries
  JUDGE  — GPT-4o LLM judge: 5-dim scoring (Relevance, Faithfulness, Completeness,
            Accuracy, Usefulness) + technique/actor coverage + hallucination score

Usage:
  # Run full evaluation (MINE2 + LLM judge):
  python run_gnn_eval.py --eval-all

  # Just retrieval metrics (no GPT cost):
  python run_gnn_eval.py --eval-mine2

  # Just LLM judge on a specific tier:
  python run_gnn_eval.py --eval-judge --tiers FACTUAL

  # Train first, then evaluate:
  python run_gnn_eval.py --train --eval-all

  # Single query (sanity check):
  python run_gnn_eval.py --query "What techniques does APT36 use?"

  # Save results to JSON:
  python run_gnn_eval.py --eval-all --output data/eval/gnn_eval.json

  # Print a previously saved results file:
  python run_gnn_eval.py --print-results data/eval/gnn_eval.json

PREREQUISITE: Modules 1-3 must be populated in Neo4j, GNN must be trained.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime


# ── Formatting helpers ────────────────────────────────────────────────────────

def section(title: str):
    print(f"\n{'='*72}")
    print(f"  {title}")
    print(f"{'='*72}")

def info(msg: str):
    print(f"  * {msg}")

def warn(msg: str):
    print(f"  [!] {msg}")

def bar(label: str, value: float, width: int = 30):
    filled = int(value * width)
    b = "#" * filled + "-" * (width - filled)
    print(f"  {label:<28} [{b}] {value:.4f}")


# ── MINE2 evaluation ──────────────────────────────────────────────────────────

def run_mine2(pipeline, tiers: list[str] | None = None, top_k: int = 20) -> dict:
    from src.module5_eval.mine2 import MINE2Evaluator
    from src.module5_eval.eval_dataset import EVAL_QUERIES

    section("MINE2 — GNN Retrieval Quality")
    print("""
  Metrics computed:
    P@K   (Precision at K)  — fraction of top-K that are relevant
    R@K   (Recall at K)     — fraction of total relevant found in top-K
    NDCG@K                  — rank-weighted precision
    MAP                     — mean average precision across all queries
    MRR                     — mean reciprocal rank (1/rank of first hit)

  Relevance: result text/name/mitre_id contains a ground-truth technique,
             actor name, or expected keyword from the query definition.
    """)

    queries = EVAL_QUERIES
    if tiers:
        queries = [q for q in queries if q["tier"] in tiers]
        info(f"Filtered to {len(queries)} queries in tiers: {tiers}")

    if not queries:
        warn("No queries match the selected tiers.")
        return {}

    def gnn_retrieve(query_str: str) -> list[dict]:
        return pipeline.retriever.retrieve(query_str, top_k=top_k)

    evaluator = MINE2Evaluator(ks=[5, 10, 20])
    result = evaluator.evaluate_retriever(gnn_retrieve, "GNN", queries=queries)
    return result


# ── LLM Judge evaluation ──────────────────────────────────────────────────────

def run_judge(pipeline, tiers: list[str] | None = None) -> dict:
    from src.module5_eval.llm_judge import LLMJudge
    from src.module5_eval.eval_dataset import EVAL_QUERIES

    section("LLM JUDGE — GNN Answer Quality (GPT-4o)")
    print("""
  Scoring dimensions (0-5 scale each):
    Relevance      (0.25) — does the answer address the query?
    Faithfulness   (0.25) — are claims grounded in retrieved context?
    Completeness   (0.20) — does it cover expected TTPs/actors?
    Accuracy       (0.20) — are technique IDs, names, CVEs correct?
    Usefulness     (0.10) — actionable for a SOC analyst?

  Additional metrics:
    Technique coverage    — % of ground-truth T-IDs mentioned
    Actor coverage        — % of ground-truth actors mentioned
    Hallucination score   — 0 (none) to 1 (severe)
    """)

    queries = EVAL_QUERIES
    if tiers:
        queries = [q for q in queries if q["tier"] in tiers]
        info(f"Filtered to {len(queries)} queries in tiers: {tiers}")

    if not queries:
        warn("No queries match the selected tiers.")
        return {}

    judge = LLMJudge()
    per_query_results = []

    for q in queries:
        print(f"\n  [{q['query_id']}] {q['tier']}: {q['query'][:65]}...")
        try:
            result = pipeline.query(q["query"])
            answer = result.get("answer", {})
            context_text = ""
            if isinstance(answer, dict):
                context_text = answer.get("summary", "") + " " + str(answer.get("ttp_analysis", ""))
            elif isinstance(answer, str):
                context_text = answer

            judgment = judge.judge_single(
                query=q["query"],
                answer=answer,
                context=context_text,
                query_meta=q,
            )
            judgment["query_id"] = q["query_id"]
            judgment["tier"] = q["tier"]
            judgment["latency_ms"] = result.get("latency_ms", 0)
            per_query_results.append(judgment)

            ws = judgment.get("weighted_score", 0)
            tc = judgment.get("technique_coverage", 0)
            hs = judgment.get("hallucination_score", 0)
            print(f"    Score={ws:.3f} | Tech coverage={tc:.2f} | Hallucination={hs:.2f}")

        except Exception as e:
            warn(f"Judge failed for {q['query_id']}: {e}")
            per_query_results.append({
                "query_id": q["query_id"],
                "tier": q["tier"],
                "error": str(e),
            })

        time.sleep(0.5)

    # Aggregate
    valid = [r for r in per_query_results if "error" not in r]
    if valid:
        import numpy as np
        agg = {
            "weighted_score":       round(float(np.mean([r.get("weighted_score", 0) for r in valid])), 4),
            "relevance":            round(float(np.mean([r.get("scores", {}).get("relevance", 0) for r in valid])), 4),
            "faithfulness":         round(float(np.mean([r.get("scores", {}).get("faithfulness", 0) for r in valid])), 4),
            "completeness":         round(float(np.mean([r.get("scores", {}).get("completeness", 0) for r in valid])), 4),
            "accuracy":             round(float(np.mean([r.get("scores", {}).get("accuracy", 0) for r in valid])), 4),
            "usefulness":           round(float(np.mean([r.get("scores", {}).get("usefulness", 0) for r in valid])), 4),
            "technique_coverage":   round(float(np.mean([r.get("technique_coverage", 0) for r in valid])), 4),
            "actor_coverage":       round(float(np.mean([r.get("actor_coverage", 0) for r in valid])), 4),
            "hallucination_score":  round(float(np.mean([r.get("hallucination_score", 0) for r in valid])), 4),
            "n_queries": len(valid),
        }

        # Tier breakdown
        tier_agg = {}
        for tier in set(r["tier"] for r in valid):
            tier_items = [r for r in valid if r.get("tier") == tier]
            tier_agg[tier] = {
                "weighted_score":   round(float(np.mean([r.get("weighted_score", 0) for r in tier_items])), 4),
                "technique_coverage": round(float(np.mean([r.get("technique_coverage", 0) for r in tier_items])), 4),
                "n": len(tier_items),
            }
    else:
        agg = {}
        tier_agg = {}

    return {
        "per_query": per_query_results,
        "aggregate": agg,
        "tier_breakdown": tier_agg,
    }


# ── Print results ─────────────────────────────────────────────────────────────

def print_mine2_results(result: dict):
    section("MINE2 RESULTS — GNN Retrieval")
    agg = result.get("aggregate", {})
    if not agg:
        warn("No aggregate results to display.")
        return

    print("\n  Overall metrics:")
    bar("P@5",     agg.get("P@5", 0))
    bar("P@10",    agg.get("P@10", 0))
    bar("P@20",    agg.get("P@20", 0))
    bar("NDCG@5",  agg.get("NDCG@5", 0))
    bar("NDCG@10", agg.get("NDCG@10", 0))
    bar("NDCG@20", agg.get("NDCG@20", 0))
    bar("MAP",     agg.get("MAP", 0))
    bar("MRR",     agg.get("MRR", 0))

    tier_bd = result.get("tier_breakdown", {})
    if tier_bd:
        print("\n  Per-tier breakdown:")
        for tier, metrics in sorted(tier_bd.items()):
            print(f"\n    [{tier}]")
            bar(f"  MAP",  metrics.get("MAP", 0))
            bar(f"  MRR",  metrics.get("MRR", 0))
            bar(f"  P@10", metrics.get("P@10", 0))

    per_q = result.get("per_query", [])
    if per_q:
        print("\n  Per-query MRR:")
        for q in per_q:
            qid = q.get("query_id", "?")
            tier = q.get("tier", "?")
            mrr = q.get("MRR", 0)
            p10 = q.get("P@10", 0)
            ndcg10 = q.get("NDCG@10", 0)
            marker = "OK" if mrr > 0 else "--"
            print(f"    [{marker}] {qid} ({tier:<12}) MRR={mrr:.3f}  P@10={p10:.3f}  NDCG@10={ndcg10:.3f}")


def print_judge_results(result: dict):
    section("LLM JUDGE RESULTS — GNN Answers")
    agg = result.get("aggregate", {})
    if not agg:
        warn("No aggregate results to display.")
        return

    print(f"\n  Overall weighted score: {agg.get('weighted_score', 0):.4f} / 5.0")
    print()
    bar("Relevance",           agg.get("relevance", 0) / 5)
    bar("Faithfulness",        agg.get("faithfulness", 0) / 5)
    bar("Completeness",        agg.get("completeness", 0) / 5)
    bar("Accuracy",            agg.get("accuracy", 0) / 5)
    bar("Usefulness",          agg.get("usefulness", 0) / 5)
    bar("Technique coverage",  agg.get("technique_coverage", 0))
    bar("Actor coverage",      agg.get("actor_coverage", 0))
    bar("Hallucination (inv)", 1 - agg.get("hallucination_score", 0))

    tier_bd = result.get("tier_breakdown", {})
    if tier_bd:
        print("\n  Per-tier weighted score:")
        for tier, metrics in sorted(tier_bd.items()):
            score = metrics.get("weighted_score", 0)
            tc = metrics.get("technique_coverage", 0)
            n = metrics.get("n", 0)
            print(f"    {tier:<12} score={score:.3f}  tech_cov={tc:.2f}  n={n}")

    per_q = result.get("per_query", [])
    if per_q:
        print("\n  Per-query scores:")
        for q in per_q:
            if "error" in q:
                print(f"    [ERR] {q.get('query_id','?')} ({q.get('tier','?')}) — {q['error'][:60]}")
                continue
            qid = q.get("query_id", "?")
            tier = q.get("tier", "?")
            ws = q.get("weighted_score", 0)
            tc = q.get("technique_coverage", 0)
            hs = q.get("hallucination_score", 0)
            lat = q.get("latency_ms", 0)
            flag = "[H]" if hs > 0.5 else "   "
            print(f"  {flag} {qid} ({tier:<12}) score={ws:.3f}  tech_cov={tc:.2f}  lat={lat}ms")


def print_full_results(results: dict):
    if "mine2" in results:
        print_mine2_results(results["mine2"])
    if "judge" in results:
        print_judge_results(results["judge"])

    section("SUMMARY")
    mine2_agg = results.get("mine2", {}).get("aggregate", {})
    judge_agg = results.get("judge", {}).get("aggregate", {})

    print(f"\n  GNN Pipeline — {results.get('timestamp', 'unknown time')}")
    if mine2_agg:
        print(f"\n  MINE2:  MAP={mine2_agg.get('MAP',0):.4f}  "
              f"NDCG@10={mine2_agg.get('NDCG@10',0):.4f}  "
              f"MRR={mine2_agg.get('MRR',0):.4f}")
    if judge_agg:
        print(f"  JUDGE:  Score={judge_agg.get('weighted_score',0):.4f}/5  "
              f"TechCov={judge_agg.get('technique_coverage',0):.2f}  "
              f"Halluc={judge_agg.get('hallucination_score',0):.2f}")
    print()


def print_results_file(path: str):
    if not os.path.exists(path):
        warn(f"Results file not found: {path}")
        return
    with open(path, encoding="utf-8") as f:
        results = json.load(f)
    print_full_results(results)


# ── Single query mode ─────────────────────────────────────────────────────────

def run_single_query(pipeline, query: str, output_path: str | None = None):
    section(f"GNN QUERY")
    print(f"\n  Query: {query}\n")
    result = pipeline.query(query)

    answer = result.get("answer", {})
    if isinstance(answer, dict):
        summary = answer.get("summary", "")
        if summary:
            print(f"\n{summary}\n")
        ttps = answer.get("ttp_analysis", [])
        if ttps:
            print(f"  Techniques ({len(ttps)}):")
            for t in ttps[:10]:
                print(f"    {t.get('technique_id',''):12s} {t.get('name',''):35s} [{t.get('tactic','')}]")
    else:
        print(answer)

    conf = result.get("confidence", {})
    meta = result.get("retrieval_metadata", {})
    print(f"\n  Confidence : {conf.get('overall', 0):.3f}  ({conf.get('label', '')})")
    print(f"  Retrieved  : {meta.get('gnn_count', 0)} nodes")
    print(f"  Latency    : {result.get('latency_ms', 0)}ms")

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str)
        info(f"Saved to {output_path}")

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="GNN Evaluation Pipeline — CTI Knowledge Graph",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--train", action="store_true",
                        help="Train GNN before evaluating")
    parser.add_argument("--force-retrain", action="store_true",
                        help="Force retrain even if embeddings exist")
    parser.add_argument("--eval-mine2", action="store_true",
                        help="Run MINE2 retrieval metrics on GNN")
    parser.add_argument("--eval-judge", action="store_true",
                        help="Run LLM judge evaluation on GNN (costs GPT-4o tokens)")
    parser.add_argument("--eval-all", action="store_true",
                        help="Run both MINE2 and LLM judge")
    parser.add_argument("--tiers", nargs="+", choices=["FACTUAL", "REASONING", "ANALYTICAL"],
                        default=None, help="Evaluate only specific query tiers")
    parser.add_argument("--top-k", type=int, default=20,
                        help="Number of nodes to retrieve per query (default: 20)")
    parser.add_argument("--query", default=None,
                        help="Run a single natural language query (sanity check)")
    parser.add_argument("--output", default=None,
                        help="Save evaluation results JSON to this path")
    parser.add_argument("--print-results", default=None, metavar="PATH",
                        help="Print a previously saved results JSON file and exit")
    args = parser.parse_args()

    # Print-only mode — no pipeline needed
    if args.print_results:
        print_results_file(args.print_results)
        return

    if not any([args.train, args.force_retrain, args.eval_mine2, args.eval_judge,
                args.eval_all, args.query]):
        parser.print_help()
        print("\n  Examples:")
        print("    python run_gnn_eval.py --eval-all")
        print("    python run_gnn_eval.py --eval-mine2 --tiers FACTUAL REASONING")
        print("    python run_gnn_eval.py --train --eval-all --output data/eval/gnn.json")
        print('    python run_gnn_eval.py --query "What malware does SideCopy deploy?"')
        sys.exit(0)

    section("GNN EVALUATION PIPELINE — CTI Knowledge Graph")
    print(f"""
  Pipeline : GNN (Module 4b) — DualGraphGNN + link prediction
  Graph    : Combined MITRE ATT&CK + Threat Report (Neo4j)
  Retrieval: 0.45*attention + 0.55*cosine_sim (128-dim embeddings)
  LLM      : gpt-4o-2024-11-20 (answer generation + judge)
  Time     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    """)

    print("  Loading GNN pipeline...", flush=True)
    from src.module4_retrieval.gnn.pipeline import GNNPipeline
    pipeline = GNNPipeline()

    results = {"timestamp": datetime.now().isoformat()}

    try:
        # Training
        if args.train or args.force_retrain:
            section("TRAINING")
            pipeline.train(force_retrain=args.force_retrain)

        # Sanity-check single query
        if args.query:
            run_single_query(pipeline, args.query, output_path=args.output)
            return

        # Check embeddings loaded
        if not pipeline.retriever._loaded:
            warn("GNN embeddings not loaded. Run with --train first.")
            sys.exit(1)

        info(f"GNN embeddings: {pipeline.retriever._embeddings.shape[0]} nodes x "
             f"{pipeline.retriever._embeddings.shape[1]} dims")

        attn = pipeline.retriever._attentions
        import numpy as np
        uniform = np.allclose(attn, attn[0])
        if uniform:
            warn("Attention weights are uniform (all ones). Retrain to get real structural weights.")
        else:
            info(f"Attention weights: min={attn.min():.4f}  max={attn.max():.4f}  "
                 f"std={attn.std():.4f}")

        # MINE2
        run_m2 = args.eval_mine2 or args.eval_all
        if run_m2:
            mine2_result = run_mine2(pipeline, tiers=args.tiers, top_k=args.top_k)
            results["mine2"] = mine2_result
            print_mine2_results(mine2_result)

        # LLM Judge
        run_j = args.eval_judge or args.eval_all
        if run_j:
            judge_result = run_judge(pipeline, tiers=args.tiers)
            results["judge"] = judge_result
            print_judge_results(judge_result)

        # Summary
        if run_m2 or run_j:
            print_full_results(results)

        # Save
        if args.output and (run_m2 or run_j):
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, default=str)
            info(f"Results saved to {args.output}")

    finally:
        pipeline.close()


if __name__ == "__main__":
    main()

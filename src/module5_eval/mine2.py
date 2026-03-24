"""
Module 5 - MINE2: Retrieval Evaluation
========================================
Evaluates retrieval quality for both GraphRAG and GNN pipelines.

Metrics:
  Precision@K  - Fraction of top-K results that are relevant
  Recall@K     - Fraction of relevant results in top-K
  NDCG@K       - Normalized Discounted Cumulative Gain
  MAP          - Mean Average Precision
  MRR          - Mean Reciprocal Rank (rank of first relevant result)

Relevance ground truth:
  For each evaluation query, "relevant" results are those that contain
  at least one of the ground_truth_techniques or ground_truth_actors.

Compares:
  - GraphRAG (Module 4a) retrieval
  - GNN (Module 4b) retrieval
  - Baseline: original hybrid retrieval (dense + sparse + graph)
"""

from __future__ import annotations
import numpy as np
import json
from typing import Callable

from src.module5_eval.eval_dataset import EVAL_QUERIES


def _is_relevant(result: dict, query_meta: dict) -> bool:
    """
    Determine if a retrieved result is relevant to the query.
    Relevant if: result text contains any ground-truth technique or actor name.
    """
    text = (result.get("metadata", {}).get("text", "") or "").lower()
    text += (result.get("metadata", {}).get("name", "") or "").lower()
    text += (result.get("metadata", {}).get("mitre_id", "") or "").lower()

    for tech_id in query_meta.get("ground_truth_techniques", []):
        if tech_id.lower() in text:
            return True
    for actor in query_meta.get("ground_truth_actors", []):
        if actor.lower() in text:
            return True
    for kw in query_meta.get("expected_keywords", []):
        if kw.lower() in text:
            return True

    return False


def precision_at_k(results: list[dict], query_meta: dict, k: int) -> float:
    top_k = results[:k]
    if not top_k:
        return 0.0
    relevant = sum(1 for r in top_k if _is_relevant(r, query_meta))
    return relevant / len(top_k)


def recall_at_k(results: list[dict], query_meta: dict, k: int) -> float:
    # Estimate total relevant as ground_truth set size
    n_relevant = max(1, len(query_meta.get("ground_truth_techniques", [])) +
                     len(query_meta.get("ground_truth_actors", [])))
    top_k = results[:k]
    found_relevant = sum(1 for r in top_k if _is_relevant(r, query_meta))
    return min(1.0, found_relevant / n_relevant)


def ndcg_at_k(results: list[dict], query_meta: dict, k: int) -> float:
    top_k = results[:k]
    if not top_k:
        return 0.0
    gains = [1.0 if _is_relevant(r, query_meta) else 0.0 for r in top_k]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    # Ideal DCG: all relevant first
    ideal_gains = sorted(gains, reverse=True)
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal_gains))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(results: list[dict], query_meta: dict) -> float:
    precisions = []
    relevant_count = 0
    for i, r in enumerate(results):
        if _is_relevant(r, query_meta):
            relevant_count += 1
            precisions.append(relevant_count / (i + 1))
    return float(np.mean(precisions)) if precisions else 0.0


def mean_reciprocal_rank(results: list[dict], query_meta: dict) -> float:
    for i, r in enumerate(results):
        if _is_relevant(r, query_meta):
            return 1.0 / (i + 1)
    return 0.0


class MINE2Evaluator:
    """Retrieval metrics evaluator for GraphRAG vs GNN vs Baseline."""

    def __init__(self, ks: list[int] = None):
        self.ks = ks or [5, 10, 20]

    def evaluate_retriever(
        self,
        retriever_fn: Callable[[str], list[dict]],
        retriever_name: str,
        queries: list[dict] | None = None,
    ) -> dict:
        """
        Evaluate a retriever function on the evaluation query set.

        retriever_fn: function that takes a query string and returns list[dict] results
        retriever_name: display name for this retriever
        queries: subset of EVAL_QUERIES to use (default: all)
        """
        queries = queries or EVAL_QUERIES
        print(f"\n[M5-MINE2] Evaluating retriever: {retriever_name} on {len(queries)} queries...")

        per_query_metrics = []
        for q in queries:
            print(f"  Query {q['query_id']} ({q['tier']}): {q['query'][:60]}...")
            try:
                results = retriever_fn(q["query"])
            except Exception as e:
                print(f"    Warning: retriever failed: {e}")
                results = []

            metrics = {"query_id": q["query_id"], "tier": q["tier"]}
            for k in self.ks:
                metrics[f"P@{k}"]    = round(precision_at_k(results, q, k), 4)
                metrics[f"R@{k}"]    = round(recall_at_k(results, q, k), 4)
                metrics[f"NDCG@{k}"] = round(ndcg_at_k(results, q, k), 4)
            metrics["AP"]  = round(average_precision(results, q), 4)
            metrics["MRR"] = round(mean_reciprocal_rank(results, q), 4)
            metrics["num_results"] = len(results)
            per_query_metrics.append(metrics)

            print(f"    P@10={metrics.get('P@10', 0):.3f} | NDCG@10={metrics.get('NDCG@10', 0):.3f} | MRR={metrics['MRR']:.3f}")

        # Aggregate across queries
        aggregate = self._aggregate_metrics(per_query_metrics)

        print(f"\n[M5-MINE2] {retriever_name} Aggregate:")
        for k, v in aggregate.items():
            if not k.startswith("_"):
                print(f"  {k}: {v}")

        # Per-tier breakdown
        tier_breakdown = self._tier_breakdown(per_query_metrics)
        print(f"\n[M5-MINE2] Per-tier breakdown:")
        for tier, metrics in tier_breakdown.items():
            print(f"  {tier}: MAP={metrics.get('MAP', 0):.3f} | MRR={metrics.get('MRR', 0):.3f}")

        return {
            "retriever": retriever_name,
            "per_query": per_query_metrics,
            "aggregate": aggregate,
            "tier_breakdown": tier_breakdown,
        }

    def _aggregate_metrics(self, per_query: list[dict]) -> dict:
        if not per_query:
            return {}
        agg = {}
        keys = [k for k in per_query[0] if k not in ("query_id", "tier")]
        for key in keys:
            vals = [q[key] for q in per_query if key in q]
            agg[key] = round(float(np.mean(vals)), 4)
        agg["MAP"] = round(float(np.mean([q["AP"] for q in per_query])), 4)
        return agg

    def _tier_breakdown(self, per_query: list[dict]) -> dict:
        tiers = {}
        for q in per_query:
            tier = q.get("tier", "UNKNOWN")
            if tier not in tiers:
                tiers[tier] = []
            tiers[tier].append(q)
        breakdown = {}
        for tier, queries in tiers.items():
            breakdown[tier] = self._aggregate_metrics(queries)
        return breakdown

    def compare_retrievers(
        self,
        retrievers: dict[str, Callable],
        queries: list[dict] | None = None,
    ) -> dict:
        """
        Compare multiple retrievers side by side.
        retrievers: {name: retriever_fn}
        """
        print("\n[M5-MINE2] === MINE2: Retrieval Comparison ===")
        all_results = {}
        for name, fn in retrievers.items():
            all_results[name] = self.evaluate_retriever(fn, name, queries)

        # Print comparison table
        print("\n[M5-MINE2] === Comparison Table ===")
        metrics_to_show = ["P@10", "NDCG@10", "MAP", "MRR"]
        header = f"{'Retriever':<30}" + "".join(f"{m:>12}" for m in metrics_to_show)
        print(header)
        print("-" * len(header))
        for name, result in all_results.items():
            agg = result.get("aggregate", {})
            row = f"{name:<30}" + "".join(
                f"{agg.get(m, 0):>12.4f}" for m in metrics_to_show
            )
            print(row)

        return all_results

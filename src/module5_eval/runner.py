"""
Module 5 - Evaluation Runner
================================
Orchestrates the full evaluation suite:
  MINE1: Knowledge graph completion (MRR, Hits@K)
  MINE2: Retrieval comparison (P@K, NDCG, MAP, MRR)
  LLM Judge: Answer quality (5-dim scoring + head-to-head)

Usage:
    from src.module5_eval.runner import EvaluationRunner
    runner = EvaluationRunner()
    results = runner.run_all()
    runner.save_results(results, "data/eval/results.json")
    runner.print_summary(results)
"""

import json
import os
import time
from datetime import datetime

from src.graph.neo4j_client import Neo4jClient
from src.module5_eval.mine1 import MINE1Evaluator
from src.module5_eval.mine2 import MINE2Evaluator
from src.module5_eval.mine1_paper import MINE1PaperEvaluator
from src.module5_eval.mine2_paper import MINE2PaperEvaluator
from src.module5_eval.llm_judge import LLMJudge
from src.module5_eval.eval_dataset import EVAL_QUERIES


class EvaluationRunner:

    def __init__(self):
        self.neo4j = Neo4jClient()
        self.mine1 = MINE1Evaluator(self.neo4j)
        self.mine2 = MINE2Evaluator(ks=[5, 10, 20])
        self.mine1_paper = MINE1PaperEvaluator(self.neo4j)
        self.mine2_paper = MINE2PaperEvaluator()
        self.judge = LLMJudge()
        self._graphrag_pipeline = None
        self._gnn_pipeline = None

    def _load_graphrag(self):
        if self._graphrag_pipeline is None:
            try:
                from src.module4_retrieval.graphrag.pipeline import GraphRAGPipelineV2
                self._graphrag_pipeline = GraphRAGPipelineV2()
                print("[M5] GraphRAG pipeline loaded")
            except Exception as e:
                print(f"[M5] Warning: GraphRAG pipeline unavailable: {e}")

    def _load_gnn(self):
        if self._gnn_pipeline is None:
            try:
                from src.module4_retrieval.gnn.pipeline import GNNPipeline
                self._gnn_pipeline = GNNPipeline()
                print("[M5] GNN pipeline loaded")
            except Exception as e:
                print(f"[M5] Warning: GNN pipeline unavailable: {e}")

    # ── MINE1 (paper style) ───────────────────────────────────────────────────

    def run_mine1_paper(self, n_samples_per_rel: int = 30) -> dict:
        print("\n" + "="*60)
        print("EVALUATION: MINE1 (Paper Style) — Knowledge Retention %")
        print("="*60)
        self.mine1_paper.n_samples = n_samples_per_rel
        return self.mine1_paper.run_all()

    # ── MINE2 (paper style) ───────────────────────────────────────────────────

    def run_mine2_paper(self, tiers: list[str] | None = None) -> dict:
        print("\n" + "="*60)
        print("EVALUATION: MINE2 (Paper Style) — RAG Correctness %")
        print("="*60)
        self._load_graphrag()
        self._load_gnn()
        graphrag_fn = self._graphrag_pipeline.query if self._graphrag_pipeline else None
        gnn_fn      = self._gnn_pipeline.query if self._gnn_pipeline else None
        if not graphrag_fn and not gnn_fn:
            print("[M5] No pipelines available for MINE2-Paper.")
            return {}
        if graphrag_fn and gnn_fn:
            return self.mine2_paper.compare(graphrag_fn, gnn_fn, tiers=tiers)
        fn   = graphrag_fn or gnn_fn
        name = "GraphRAG-V2" if graphrag_fn else "GNN-V1"
        return {"single": self.mine2_paper.evaluate_pipeline(fn, name, tiers=tiers)}

    # ── MINE1 ─────────────────────────────────────────────────────────────────

    def run_mine1(self, n_samples: int = 200) -> dict:
        print("\n" + "="*60)
        print("EVALUATION: MINE1 - Knowledge Graph Completion")
        print("="*60)
        return self.mine1.run_all(n_samples)

    # ── MINE2 ─────────────────────────────────────────────────────────────────

    def run_mine2(self, queries: list[dict] | None = None) -> dict:
        print("\n" + "="*60)
        print("EVALUATION: MINE2 - Retrieval Quality")
        print("="*60)

        self._load_graphrag()
        self._load_gnn()

        retrievers = {}

        if self._graphrag_pipeline:
            def graphrag_retrieve(q: str) -> list[dict]:
                return self._graphrag_pipeline.graphrag_retriever.retrieve(q, mode="hybrid")
            retrievers["GraphRAG-Hybrid"] = graphrag_retrieve

        if self._gnn_pipeline:
            def gnn_retrieve(q: str) -> list[dict]:
                return self._gnn_pipeline.retriever.retrieve(q)
            retrievers["GNN"] = gnn_retrieve

        # Baseline: original graph retriever
        try:
            from src.retrieval.graph_retriever import GraphRetriever
            graph_retriever = GraphRetriever(self.neo4j)
            retrievers["Baseline-Graph"] = graph_retriever.retrieve
        except Exception:
            pass

        if not retrievers:
            print("[M5] No retrievers available for MINE2.")
            return {}

        return self.mine2.compare_retrievers(retrievers, queries)

    # ── LLM Judge ─────────────────────────────────────────────────────────────

    def run_llm_judge(
        self,
        queries: list[dict] | None = None,
        tiers: list[str] | None = None,
    ) -> dict:
        print("\n" + "="*60)
        print("EVALUATION: LLM-as-Judge")
        print("="*60)

        eval_queries = queries or EVAL_QUERIES
        if tiers:
            eval_queries = [q for q in eval_queries if q["tier"] in tiers]

        self._load_graphrag()
        self._load_gnn()

        results = {}

        if self._graphrag_pipeline:
            results["graphrag"] = self.judge.evaluate_pipeline(
                pipeline_fn=self._graphrag_pipeline.query,
                pipeline_name="GraphRAG-V2",
                queries=eval_queries,
            )

        if self._gnn_pipeline:
            results["gnn"] = self.judge.evaluate_pipeline(
                pipeline_fn=self._gnn_pipeline.query,
                pipeline_name="GNN-V1",
                queries=eval_queries,
            )

        # Head-to-head comparison
        if "graphrag" in results and "gnn" in results:
            results["head_to_head"] = self.judge.head_to_head(
                results["graphrag"], results["gnn"]
            )

        return results

    # ── Full evaluation ───────────────────────────────────────────────────────

    def run_all(
        self,
        run_mine1: bool = True,
        run_mine2: bool = True,
        run_judge: bool = True,
        run_mine1_paper: bool = True,
        run_mine2_paper: bool = True,
        judge_tiers: list[str] | None = None,
        mine1_samples: int = 200,
        mine1_paper_samples: int = 30,
    ) -> dict:
        print("\n" + "="*60)
        print("MODULE 5: FULL EVALUATION SUITE")
        print("="*60)

        results = {
            "timestamp": datetime.now().isoformat(),
            "num_eval_queries": len(EVAL_QUERIES),
        }

        if run_mine1:
            results["mine1"] = self.run_mine1(mine1_samples)

        if run_mine1_paper:
            results["mine1_paper"] = self.run_mine1_paper(mine1_paper_samples)

        if run_mine2:
            results["mine2"] = self.run_mine2()

        if run_mine2_paper:
            results["mine2_paper"] = self.run_mine2_paper(tiers=judge_tiers)

        if run_judge:
            results["llm_judge"] = self.run_llm_judge(tiers=judge_tiers)

        self.print_summary(results)
        return results

    def save_results(self, results: dict, output_path: str = "data/eval/results.json"):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n[M5] Results saved to {output_path}")

    def print_summary(self, results: dict):  # noqa: C901
        W = 70

        # ══ HEADLINE PAPER SCORES — printed first, large and clear ══════════
        m1p = results.get("mine1_paper", {})
        m2p = results.get("mine2_paper", {})
        if m1p or m2p:
            print("\n" + "█" * W)
            print(f"  PAPER FINAL SCORES  (arXiv 2502.09956 — MINE benchmark)")
            print("█" * W)

            if m1p:
                score    = m1p.get("overall_pct", 0)
                bases    = m1p.get("paper_baselines", {})
                b        = "█" * int(score / 5) + "░" * (20 - int(score / 5))
                print(f"\n  MINE1  Knowledge Retention Score")
                print(f"  Our CTI-KG  : {score:6.2f}%  {b}")
                print(f"  ─── paper baselines ───────────────────────")
                print(f"  KGGen       : {bases.get('KGGen',0):6.2f}%  (best in paper)")
                print(f"  GraphRAG    : {bases.get('GraphRAG_paper',0):6.2f}%")
                print(f"  OpenIE      : {bases.get('OpenIE',0):6.2f}%")

            if m2p:
                gr   = m2p.get("graphrag", {})
                gnn  = m2p.get("gnn", {})
                print(f"\n  MINE2  RAG Correctness Score  (binary correct/incorrect per query)")
                if gr:
                    pct = gr.get("score_pct", 0)
                    b   = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                    print(f"  GraphRAG-V2 : {pct:6.2f}%  {b}  ({gr.get('n_correct',0)}/{gr.get('n_total',0)} correct)")
                if gnn:
                    pct = gnn.get("score_pct", 0)
                    b   = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                    print(f"  GNN-V1      : {pct:6.2f}%  {b}  ({gnn.get('n_correct',0)}/{gnn.get('n_total',0)} correct)")
                if m2p.get("winner"):
                    print(f"  Winner      : {m2p['winner']}")

            print("█" * W)

        print("\n" + "=" * W)
        print("  FULL EVALUATION RESULTS")
        print("=" * W)

        # ══ MINE1 paper — per-relation breakdown ════════════════════════════
        if m1p:
            per_rel = m1p.get("per_relation", {})
            print(f"\n  MINE1 (paper) — per-relation breakdown")
            print(f"  {'Relation':<24} {'Score':>6}  {'Bar':20}  n")
            print(f"  {'─'*60}")
            for rel, rel_r in per_rel.items():
                if rel_r.get("n_evaluated", 0) > 0:
                    pct = rel_r["score_pct"]
                    b   = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                    print(f"  {rel:<24} {pct:5.1f}%  {b}  ({rel_r['n_inferable']}/{rel_r['n_evaluated']})")

        # ══ MINE2 paper — per-tier breakdown ════════════════════════════════
        if m2p:
            print(f"\n  MINE2 (paper) — per-tier breakdown")
            for pk, pname in [("graphrag", "GraphRAG-V2"), ("gnn", "GNN-V1")]:
                pr = m2p.get(pk, {})
                if not pr:
                    continue
                t_cov = pr.get("avg_technique_coverage", 0)
                a_cov = pr.get("avg_actor_coverage", 0)
                print(f"  {pname}  tech_cov={t_cov:.2f}  actor_cov={a_cov:.2f}")
                for tier in ["FACTUAL", "REASONING", "ANALYTICAL"]:
                    ts = pr.get("per_tier", {}).get(tier, {})
                    if ts:
                        print(f"    {tier:<12}: {ts['score_pct']:5.1f}%  ({ts['n_correct']}/{ts['n_total']})")

        if "mine2_paper" in results:
            r = results["mine2_paper"]
            print(f"\n  MINE2 — RAG Correctness  (% of queries answered correctly)")
            print(f"  Method: LLM-as-Judge binary correct/incorrect on 15 CTI queries")
            for pk, pname in [("graphrag", "GraphRAG-V2"), ("gnn", "GNN-V1")]:
                pr = r.get(pk, {})
                if pr:
                    pct = pr.get("score_pct", 0)
                    nc  = pr.get("n_correct", 0)
                    nt  = pr.get("n_total", 0)
                    b   = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                    print(f"  {pname:<20}: {pct:6.2f}%  {b}  ({nc}/{nt} correct)")
                    tier_scores = pr.get("per_tier", {})
                    for tier in ["FACTUAL", "REASONING", "ANALYTICAL"]:
                        ts = tier_scores.get(tier, {})
                        if ts:
                            print(f"    {tier:<12}: {ts['score_pct']:5.1f}%  "
                                  f"({ts['n_correct']}/{ts['n_total']})")
            if r.get("winner"):
                print(f"  Winner: {r['winner']}")

        # ══ MINE1 — KG LINK PREDICTION ═══════════════════════════════════════
        if "mine1" in results:
            print(f"\n  {'─'*W}")
            print(f"  MINE1 (ours) — KG Link Prediction")
            print(f"  {'Relationship':<42} {'MRR':>7} {'H@1':>6} {'H@5':>6} {'H@10':>6}  n")
            print(f"  {'─'*72}")
            seen = set()
            for eval_type, type_results in results["mine1"].items():
                for rel, metrics in type_results.items():
                    if not isinstance(metrics, dict) or rel in seen:
                        continue
                    if metrics.get("num_evaluated", 0) == 0:
                        continue
                    seen.add(rel)
                    print(f"  {rel:<42} "
                          f"{metrics.get('mrr',0):7.4f} "
                          f"{metrics.get('hits@1',0):6.4f} "
                          f"{metrics.get('hits@5',0):6.4f} "
                          f"{metrics.get('hits@10',0):6.4f}  "
                          f"{metrics.get('num_evaluated',0)}")

        # ══ MINE2 — RETRIEVAL METRICS ════════════════════════════════════════
        if "mine2" in results:
            print(f"\n  {'─'*W}")
            print(f"  MINE2 (ours) — Retrieval Quality")
            print(f"  {'Retriever':<28} {'P@10':>6} {'NDCG@10':>8} {'MAP':>7} {'MRR':>7}")
            print(f"  {'─'*60}")
            for retriever_name, r in results["mine2"].items():
                if isinstance(r, dict) and "aggregate" in r:
                    agg = r["aggregate"]
                    print(f"  {retriever_name:<28} "
                          f"{agg.get('P@10',0):6.4f} "
                          f"{agg.get('NDCG@10',0):8.4f} "
                          f"{agg.get('MAP',0):7.4f} "
                          f"{agg.get('MRR',0):7.4f}")

        # ══ LLM JUDGE ════════════════════════════════════════════════════════
        if "llm_judge" in results:
            print(f"\n  {'─'*W}")
            print(f"  LLM Judge — Answer Quality (GPT-4o, 1–5 scale)")
            print(f"  {'Pipeline':<18} {'Overall':>8} {'Relev':>7} {'Faith':>7} "
                  f"{'Compl':>7} {'Accur':>7} {'TechCov':>8}")
            print(f"  {'─'*72}")
            judge_r = results["llm_judge"]
            for pipeline_name in ["graphrag", "gnn"]:
                if pipeline_name not in judge_r:
                    continue
                pr = judge_r[pipeline_name]
                if "aggregate" not in pr:
                    continue
                agg  = pr["aggregate"]
                name = pr.get("pipeline", pipeline_name)
                print(f"  {name:<18} "
                      f"{agg.get('overall',0):8.3f} "
                      f"{agg.get('relevance',0):7.3f} "
                      f"{agg.get('faithfulness',0):7.3f} "
                      f"{agg.get('completeness',0):7.3f} "
                      f"{agg.get('accuracy',0):7.3f} "
                      f"{agg.get('technique_coverage',0):8.3f}")
            if "head_to_head" in judge_r:
                h2h = judge_r["head_to_head"]
                print(f"\n  Head-to-Head: {h2h['pipeline_a']} wins {h2h['wins_a']} | "
                      f"{h2h['pipeline_b']} wins {h2h['wins_b']} | "
                      f"Ties {h2h['ties']}")

        print(f"\n  Timestamp : {results.get('timestamp','')}")
        print(f"  Queries   : {results.get('num_eval_queries', 15)}")
        print("=" * W)

    def close(self):
        self.neo4j.close()

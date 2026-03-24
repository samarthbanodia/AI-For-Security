"""
Module 5 - MINE2 (Paper Style)
================================
Replicates the MINE2 evaluation from:
  "MINE: A Knowledge Graph Evaluation Benchmark" (arXiv 2502.09956v2)

Original methodology:
  - WikiQA dataset (20,400 questions from Wikipedia articles)
  - Single aggregated KG from all referenced articles
  - Top-10 triples via BM25 + semantic similarity, +10 triples from 2-hop expansion
  - LM generates answer from 20 triples + source text
  - LLM-as-Judge evaluates answer correctness (binary: correct / incorrect)
  - Score = % of questions answered correctly

Paper result: "KGGen and GraphRAG performed comparably"

Our adaptation (CTI domain):
  - 15 CTI evaluation queries (our EVAL_QUERIES dataset)
  - For each query: run through GraphRAG pipeline AND GNN pipeline
  - LLM judge evaluates correctness binary (correct=1, incorrect=0)
  - Correctness criteria: does the answer contain the ground-truth techniques/actors?
    and is it factually coherent?
  - Score = % of queries answered correctly per pipeline

This gives a single % comparable to the paper's MINE2 format.
"""

from __future__ import annotations
import json
import openai
from src.config import settings
from src.module5_eval.eval_dataset import EVAL_QUERIES


MINE2_PAPER_JUDGE_PROMPT = """You are an expert cybersecurity threat intelligence evaluator.

QUERY: {query}

GROUND TRUTH (what a correct answer should cover):
  Expected techniques : {techniques}
  Expected actors     : {actors}
  Expected keywords   : {keywords}

PIPELINE ANSWER:
{answer}

Is this answer CORRECT? An answer is correct if it:
1. Directly addresses the query
2. Mentions at least 50% of the expected techniques (if any are listed)
3. Identifies the correct threat actors (if listed)
4. Contains factually accurate CTI information (no major hallucinations)
5. Would be useful to a SOC analyst working this query

Answer with JSON only:
{{
  "correct": true/false,
  "score": 0 or 1,
  "technique_coverage": <fraction 0.0-1.0 of expected techniques mentioned>,
  "actor_coverage": <fraction 0.0-1.0 of expected actors mentioned>,
  "reasoning": "one sentence",
  "failure_mode": "none | missing_techniques | wrong_attribution | hallucination | off_topic"
}}"""


def _extract_answer_text(result: dict) -> str:
    """Pull plain text from a pipeline result dict."""
    answer = result.get("answer", {})
    if isinstance(answer, str):
        return answer[:2000]
    if isinstance(answer, dict):
        parts = []
        if answer.get("summary"):
            parts.append(answer["summary"])
        ttps = answer.get("ttp_analysis", [])
        for t in ttps[:10]:
            parts.append(f"{t.get('technique_id','')} {t.get('name','')} [{t.get('tactic','')}]")
        findings = answer.get("key_findings", [])
        for f in findings[:5]:
            parts.append(f.get("finding", ""))
        attr = answer.get("attribution", {})
        if attr.get("primary_actor"):
            parts.append(f"Primary actor: {attr['primary_actor']}")
        return "\n".join(parts)[:2000]
    return str(answer)[:2000]


def _judge_answer(
    openai_client: openai.OpenAI,
    query_entry: dict,
    answer_text: str,
) -> dict:
    """GPT-4o binary correctness judgment."""
    prompt = MINE2_PAPER_JUDGE_PROMPT.format(
        query=query_entry["query"],
        techniques=", ".join(query_entry.get("ground_truth_techniques", [])) or "none specified",
        actors=", ".join(query_entry.get("ground_truth_actors", [])) or "none specified",
        keywords=", ".join(query_entry.get("expected_keywords", [])) or "none specified",
        answer=answer_text,
    )
    try:
        resp = openai_client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=200,
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content)
    except Exception as e:
        return {
            "correct": False,
            "score": 0,
            "technique_coverage": 0.0,
            "actor_coverage": 0.0,
            "reasoning": str(e),
            "failure_mode": "error",
        }


class MINE2PaperEvaluator:
    """
    Paper-style MINE2: % of CTI queries correctly answered by each pipeline.
    """

    def __init__(self):
        self.openai_client = openai.OpenAI(api_key=settings.openai_api_key)

    def evaluate_pipeline(
        self,
        pipeline_fn,
        pipeline_name: str,
        queries: list[dict] | None = None,
        tiers: list[str] | None = None,
    ) -> dict:
        """
        Run MINE2 on a single pipeline.

        Args:
            pipeline_fn: callable(query_str) -> result dict
            pipeline_name: display name
            queries: use EVAL_QUERIES if None
            tiers: filter by tier if provided
        """
        eval_queries = queries or EVAL_QUERIES
        if tiers:
            eval_queries = [q for q in eval_queries if q["tier"] in tiers]

        print(f"\n[M5-MINE2-Paper] Evaluating {pipeline_name} on {len(eval_queries)} queries...")

        per_query = []
        n_correct = 0

        for q in eval_queries:
            qid   = q["query_id"]
            tier  = q["tier"]
            query = q["query"]
            print(f"  {qid} ({tier}): {query[:55]}...")

            # Run pipeline
            try:
                result = pipeline_fn(query)
                answer_text = _extract_answer_text(result)
                pipeline_error = None
            except Exception as e:
                answer_text = ""
                pipeline_error = str(e)
                print(f"    Pipeline error: {e}")

            if not answer_text:
                judgment = {
                    "correct": False, "score": 0,
                    "technique_coverage": 0.0, "actor_coverage": 0.0,
                    "reasoning": f"Pipeline error: {pipeline_error}",
                    "failure_mode": "pipeline_error",
                }
            else:
                judgment = _judge_answer(self.openai_client, q, answer_text)

            correct = bool(judgment.get("correct", False))
            if correct:
                n_correct += 1

            result_entry = {
                "query_id": qid,
                "tier": tier,
                "query": query,
                "correct": correct,
                "score": judgment.get("score", 0),
                "technique_coverage": judgment.get("technique_coverage", 0.0),
                "actor_coverage": judgment.get("actor_coverage", 0.0),
                "reasoning": judgment.get("reasoning", ""),
                "failure_mode": judgment.get("failure_mode", "none"),
            }
            per_query.append(result_entry)

            status = "✓" if correct else "✗"
            print(f"    {status} tech_cov={judgment.get('technique_coverage',0):.2f}  "
                  f"actor_cov={judgment.get('actor_coverage',0):.2f}  "
                  f"[{judgment.get('failure_mode','none')}]")

        total = len(per_query)
        score_pct = (n_correct / total * 100) if total else 0.0

        # Per-tier breakdown
        tier_scores = {}
        for tier_name in ["FACTUAL", "REASONING", "ANALYTICAL"]:
            tier_qs = [r for r in per_query if r["tier"] == tier_name]
            if tier_qs:
                tier_correct = sum(1 for r in tier_qs if r["correct"])
                tier_scores[tier_name] = {
                    "score_pct": round(tier_correct / len(tier_qs) * 100, 2),
                    "n_correct": tier_correct,
                    "n_total": len(tier_qs),
                }

        # Failure mode distribution
        failure_modes = {}
        for r in per_query:
            fm = r.get("failure_mode", "none")
            failure_modes[fm] = failure_modes.get(fm, 0) + 1

        print(f"\n  {pipeline_name} MINE2 score: {score_pct:.2f}%  ({n_correct}/{total} correct)")

        return {
            "pipeline": pipeline_name,
            "score_pct": round(score_pct, 2),
            "n_correct": n_correct,
            "n_total": total,
            "per_query": per_query,
            "per_tier": tier_scores,
            "failure_modes": failure_modes,
            "avg_technique_coverage": round(
                sum(r["technique_coverage"] for r in per_query) / max(total, 1), 3
            ),
            "avg_actor_coverage": round(
                sum(r["actor_coverage"] for r in per_query) / max(total, 1), 3
            ),
        }

    def compare(
        self,
        graphrag_fn,
        gnn_fn,
        queries: list[dict] | None = None,
        tiers: list[str] | None = None,
    ) -> dict:
        """Run MINE2 on both pipelines and compare."""
        print("\n[M5-MINE2-Paper] === MINE2: KG-Assisted RAG Correctness ===")
        print("[M5-MINE2-Paper] Methodology: LLM-as-Judge binary correctness on 15 CTI queries")

        graphrag_result = self.evaluate_pipeline(graphrag_fn, "GraphRAG-V2", queries, tiers)
        gnn_result      = self.evaluate_pipeline(gnn_fn, "GNN-V1", queries, tiers)

        winner = (
            "GraphRAG-V2" if graphrag_result["score_pct"] > gnn_result["score_pct"]
            else "GNN-V1" if gnn_result["score_pct"] > graphrag_result["score_pct"]
            else "Tie"
        )

        print(f"\n[M5-MINE2-Paper] Results:")
        print(f"  GraphRAG-V2 : {graphrag_result['score_pct']:.2f}%")
        print(f"  GNN-V1      : {gnn_result['score_pct']:.2f}%")
        print(f"  Winner      : {winner}")

        return {
            "graphrag": graphrag_result,
            "gnn": gnn_result,
            "winner": winner,
            "methodology": "LLM-as-Judge binary correctness (correct=1, incorrect=0)",
        }

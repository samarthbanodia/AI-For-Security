"""
Module 5 - LLM-as-Judge Evaluation
=====================================
Uses GPT-4o to evaluate generated answers on 5 dimensions.

Scoring dimensions (each 0-5):
  1. RELEVANCE      - Does the answer address the question asked?
  2. FAITHFULNESS   - Is the answer grounded in the retrieved context? (no hallucinations)
  3. COMPLETENESS   - Does the answer cover all expected ground-truth elements?
  4. ACCURACY       - Is the information factually correct (ATT&CK IDs, actor names, etc.)?
  5. USEFULNESS     - Would a SOC analyst find this useful for their work?

Additionally:
  - TECHNIQUE_COVERAGE: % of ground_truth_techniques mentioned
  - ACTOR_COVERAGE: % of ground_truth_actors mentioned
  - HALLUCINATION_SCORE: 0 = no hallucinations, 1 = severe hallucinations

For each evaluation query, the judge compares answers from:
  - GraphRAG pipeline
  - GNN pipeline
  - (optionally) Baseline pipeline

Output:
  - Per-query scores for each pipeline
  - Aggregate scores with 95% CI
  - Head-to-head comparison: GraphRAG vs GNN
  - Qualitative analysis of failure modes
"""

from __future__ import annotations
import json
import re
import time
import openai
import numpy as np

from src.config import settings
from src.module5_eval.eval_dataset import EVAL_QUERIES


LLM_JUDGE_SYSTEM_PROMPT = """You are an expert cybersecurity threat intelligence evaluator.
Your task is to evaluate the quality of an AI system's response to a threat intelligence query.

Evaluate the response on 5 dimensions (score each 0-5):

1. RELEVANCE (0-5): Does the answer directly address the query?
   5 = Perfectly on-topic | 0 = Completely off-topic

2. FAITHFULNESS (0-5): Is every claim in the answer grounded in the provided context?
   5 = All claims verifiable from context | 0 = Major hallucinations present

3. COMPLETENESS (0-5): Does the answer cover the key expected elements?
   5 = All expected elements covered | 0 = Major gaps

4. ACCURACY (0-5): Are specific facts correct? (ATT&CK IDs, actor names, CVE numbers, etc.)
   5 = All facts verifiable and correct | 0 = Significant factual errors

5. USEFULNESS (0-5): Would a SOC analyst find this answer actionable and useful?
   5 = Highly actionable with clear takeaways | 0 = Not useful

Also identify:
- hallucination_examples: list of specific false claims (empty list if none)
- missing_elements: list of expected elements that were absent
- strengths: what the answer did well (1-3 bullet points)
- improvements: how the answer could be improved (1-3 bullet points)

Return ONLY valid JSON:
{
  "relevance": <0-5>,
  "faithfulness": <0-5>,
  "completeness": <0-5>,
  "accuracy": <0-5>,
  "usefulness": <0-5>,
  "overall": <weighted average>,
  "hallucination_examples": [...],
  "missing_elements": [...],
  "strengths": [...],
  "improvements": [...],
  "rationale": "<1-2 sentence explanation of overall score>"
}"""


class LLMJudge:

    def __init__(self):
        self.client = openai.OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model
        # Dimension weights for overall score
        self.weights = {
            "relevance":    0.25,
            "faithfulness": 0.25,
            "completeness": 0.20,
            "accuracy":     0.20,
            "usefulness":   0.10,
        }

    def _compute_coverage(self, answer_text: str, query_meta: dict) -> dict:
        """Compute technique and actor coverage from answer text."""
        text = answer_text.lower()
        techs = query_meta.get("ground_truth_techniques", [])
        actors = query_meta.get("ground_truth_actors", [])
        tech_hits = sum(1 for t in techs if t.lower() in text)
        actor_hits = sum(1 for a in actors if a.lower() in text)
        halluc = sum(1 for kw in query_meta.get("negative_keywords", []) if kw.lower() in text)
        return {
            "technique_coverage": round(tech_hits / len(techs), 4) if techs else 1.0,
            "actor_coverage": round(actor_hits / len(actors), 4) if actors else 1.0,
            "hallucination_score": 1.0 if halluc > 0 else 0.0,
            "expected_keyword_coverage": round(
                sum(1 for kw in query_meta.get("expected_keywords", []) if kw.lower() in text)
                / max(len(query_meta.get("expected_keywords", [])), 1), 4
            ),
        }

    def judge_single(
        self,
        query: str,
        answer: dict | str,
        context_used: str = "",
        query_meta: dict | None = None,
    ) -> dict:
        """
        Judge a single answer.
        answer can be a dict (with 'answer_text' key) or a string.
        """
        if isinstance(answer, dict):
            answer_text = (
                answer.get("answer_text") or
                answer.get("response") or
                str(answer.get("answer", ""))
            )
        else:
            answer_text = str(answer)

        if not answer_text:
            return {
                "relevance": 0, "faithfulness": 0, "completeness": 0,
                "accuracy": 0, "usefulness": 0, "overall": 0.0,
                "error": "empty_answer",
            }

        expected_elements = ""
        if query_meta:
            techs = query_meta.get("ground_truth_techniques", [])
            actors = query_meta.get("ground_truth_actors", [])
            kws = query_meta.get("expected_keywords", [])
            expected_elements = (
                f"\nExpected techniques: {', '.join(techs) if techs else 'N/A'}"
                f"\nExpected actors: {', '.join(actors) if actors else 'N/A'}"
                f"\nExpected keywords: {', '.join(kws[:10]) if kws else 'N/A'}"
            )

        user_content = (
            f"QUERY: {query}\n\n"
            f"{expected_elements}\n\n"
            f"CONTEXT USED (excerpt):\n{context_used[:2000] if context_used else 'Not provided'}\n\n"
            f"ANSWER TO EVALUATE:\n{answer_text[:3000]}"
        )

        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": LLM_JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                    max_tokens=1024,
                )
                scores = json.loads(resp.choices[0].message.content)

                # Compute weighted overall if not provided
                if "overall" not in scores or scores["overall"] == 0:
                    scores["overall"] = round(sum(
                        scores.get(dim, 0) * w
                        for dim, w in self.weights.items()
                    ), 3)

                # Add coverage metrics
                if query_meta:
                    coverage = self._compute_coverage(answer_text, query_meta)
                    scores.update(coverage)

                return scores

            except Exception as e:
                if attempt < 2:
                    time.sleep(1)
                else:
                    return {
                        "relevance": 0, "faithfulness": 0, "completeness": 0,
                        "accuracy": 0, "usefulness": 0, "overall": 0.0,
                        "error": str(e),
                    }

    def evaluate_pipeline(
        self,
        pipeline_fn,    # callable: query_str -> dict (with 'answer' field)
        pipeline_name: str,
        queries: list[dict] | None = None,
    ) -> dict:
        """Evaluate a full pipeline on all evaluation queries."""
        queries = queries or EVAL_QUERIES
        print(f"\n[M5-Judge] Evaluating pipeline: {pipeline_name} on {len(queries)} queries...")

        per_query_scores = []
        for q in queries:
            qid = q["query_id"]
            tier = q["tier"]
            print(f"  Query {qid} ({tier}): {q['query'][:60]}...")
            try:
                result = pipeline_fn(q["query"])
                answer = result.get("answer", {})
                # Extract plain text from nested answer dict
                if isinstance(answer, dict):
                    answer_text = (
                        answer.get("response") or
                        answer.get("answer_text") or
                        answer.get("summary") or
                        str(answer)
                    )
                else:
                    answer_text = str(answer)

                # Get context used (for faithfulness evaluation)
                ctx = result.get("context", "")
                if not ctx and isinstance(answer, dict):
                    ctx = answer.get("context", "")
            except Exception as e:
                print(f"    Pipeline error: {e}")
                answer_text = ""
                ctx = ""

            scores = self.judge_single(
                q["query"], answer_text, context_used=ctx, query_meta=q
            )
            scores["query_id"] = qid
            scores["tier"] = tier
            per_query_scores.append(scores)

            print(
                f"    R={scores.get('relevance',0)}/5 "
                f"F={scores.get('faithfulness',0)}/5 "
                f"C={scores.get('completeness',0)}/5 "
                f"A={scores.get('accuracy',0)}/5 "
                f"→ overall={scores.get('overall',0):.2f}"
            )
            time.sleep(0.5)

        aggregate = self._aggregate_scores(per_query_scores)
        tier_breakdown = self._tier_breakdown(per_query_scores)

        print(f"\n[M5-Judge] {pipeline_name} Aggregate:")
        for dim in ["relevance", "faithfulness", "completeness", "accuracy", "usefulness", "overall"]:
            print(f"  {dim}: {aggregate.get(dim, 0):.3f}/5")
        if "technique_coverage" in aggregate:
            print(f"  technique_coverage: {aggregate['technique_coverage']:.3f}")
        if "actor_coverage" in aggregate:
            print(f"  actor_coverage: {aggregate['actor_coverage']:.3f}")

        return {
            "pipeline": pipeline_name,
            "per_query": per_query_scores,
            "aggregate": aggregate,
            "tier_breakdown": tier_breakdown,
        }

    def _aggregate_scores(self, per_query: list[dict]) -> dict:
        if not per_query:
            return {}
        numeric_keys = [
            "relevance", "faithfulness", "completeness", "accuracy", "usefulness",
            "overall", "technique_coverage", "actor_coverage", "hallucination_score",
            "expected_keyword_coverage",
        ]
        agg = {}
        for key in numeric_keys:
            vals = [q[key] for q in per_query if key in q and isinstance(q[key], (int, float))]
            if vals:
                agg[key] = round(float(np.mean(vals)), 4)
                agg[f"{key}_std"] = round(float(np.std(vals)), 4)
        return agg

    def _tier_breakdown(self, per_query: list[dict]) -> dict:
        tiers: dict[str, list] = {}
        for q in per_query:
            tier = q.get("tier", "UNKNOWN")
            tiers.setdefault(tier, []).append(q)
        return {tier: self._aggregate_scores(qs) for tier, qs in tiers.items()}

    def head_to_head(
        self,
        pipeline_a_results: dict,
        pipeline_b_results: dict,
    ) -> dict:
        """
        Compare two pipeline evaluations head-to-head per query.
        Returns win/loss/tie counts and per-query comparison.
        """
        a_by_qid = {q["query_id"]: q for q in pipeline_a_results.get("per_query", [])}
        b_by_qid = {q["query_id"]: q for q in pipeline_b_results.get("per_query", [])}

        wins_a = 0
        wins_b = 0
        ties = 0
        comparisons = []

        for qid in set(a_by_qid) | set(b_by_qid):
            a_score = a_by_qid.get(qid, {}).get("overall", 0)
            b_score = b_by_qid.get(qid, {}).get("overall", 0)
            if a_score > b_score + 0.1:
                winner = pipeline_a_results["pipeline"]
                wins_a += 1
            elif b_score > a_score + 0.1:
                winner = pipeline_b_results["pipeline"]
                wins_b += 1
            else:
                winner = "TIE"
                ties += 1
            comparisons.append({
                "query_id": qid,
                f"{pipeline_a_results['pipeline']}_score": a_score,
                f"{pipeline_b_results['pipeline']}_score": b_score,
                "winner": winner,
            })

        print(f"\n[M5-Judge] Head-to-Head: {pipeline_a_results['pipeline']} vs {pipeline_b_results['pipeline']}")
        print(f"  {pipeline_a_results['pipeline']} wins: {wins_a}")
        print(f"  {pipeline_b_results['pipeline']} wins: {wins_b}")
        print(f"  Ties: {ties}")

        return {
            "pipeline_a": pipeline_a_results["pipeline"],
            "pipeline_b": pipeline_b_results["pipeline"],
            "wins_a": wins_a,
            "wins_b": wins_b,
            "ties": ties,
            "comparisons": comparisons,
        }

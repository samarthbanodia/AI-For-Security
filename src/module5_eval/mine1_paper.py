"""
Module 5 - MINE1 (Paper Style)
================================
Replicates the MINE1 evaluation from:
  "MINE: A Knowledge Graph Evaluation Benchmark" (arXiv 2502.09956v2)

Original methodology:
  - 100 articles, 15 ground-truth facts each
  - Facts embedded → top-k KG nodes retrieved (2-hop expansion)
  - LLM judges whether each fact is inferable from the retrieved subgraph
  - Score = % of facts judged as inferable (averaged across articles)
  - Manual validation: 90.2% LLM-human agreement (Pearson r=0.80)

Paper scores (for comparison):
  KGGen    : 66.07%
  GraphRAG : 47.80%
  OpenIE   : 29.84%

Our adaptation (CTI domain):
  - Ground-truth facts = known MITRE relationships (USES, MITIGATES, ATTRIBUTED_TO)
    plus Module 3 bridge edges (SAME_AS, MAPS_TO)
  - Fact statement: natural language e.g. "APT36 uses Spearphishing Attachment (T1566.001)"
  - Retrieval: 2-hop Cypher subgraph expansion from head entity
  - LLM judge: GPT-4o binary (1 = inferable, 0 = not inferable)
  - Score = % inferable, reported per relationship type + overall

This gives a single interpretable % comparable to the paper's reported numbers.
"""

from __future__ import annotations
import json
import random
import openai
from src.config import settings
from src.graph.neo4j_client import Neo4jClient


MINE1_PAPER_JUDGE_PROMPT = """You are an expert cybersecurity knowledge graph evaluator.

Given a FACT and a KNOWLEDGE GRAPH SUBGRAPH, determine whether the fact can be
inferred or directly read from the subgraph.

FACT: {fact}

KNOWLEDGE GRAPH SUBGRAPH (2-hop neighborhood of the subject entity):
{subgraph}

Can the fact be inferred from this subgraph?

Answer with JSON only:
{{
  "inferable": true/false,
  "reasoning": "one sentence explanation",
  "confidence": "high/medium/low"
}}"""


# Relationship types to sample as ground-truth facts
FACT_TEMPLATES = {
    "USES": {
        "cypher": """
            MATCH (a)-[:USES]->(t:Technique)
            WHERE (a:ThreatActor OR a:Malware OR a:Tool)
            AND a.name IS NOT NULL AND t.name IS NOT NULL
            RETURN labels(a)[0] as src_type, a.name as src,
                   t.name as tgt, t.mitre_id as tgt_id
            LIMIT 500
        """,
        "template": "{src} uses the technique {tgt} ({tgt_id})",
    },
    "MITIGATES": {
        "cypher": """
            MATCH (m:Mitigation)-[:MITIGATES]->(t:Technique)
            WHERE m.name IS NOT NULL AND t.name IS NOT NULL
            RETURN m.name as src, t.name as tgt, t.mitre_id as tgt_id,
                   'Mitigation' as src_type
            LIMIT 300
        """,
        "template": "{src} mitigates the technique {tgt} ({tgt_id})",
    },
    "ATTRIBUTED_TO": {
        "cypher": """
            MATCH (c:Campaign)-[:ATTRIBUTED_TO]->(a:ThreatActor)
            WHERE c.name IS NOT NULL AND a.name IS NOT NULL
            RETURN c.name as src, a.name as tgt, '' as tgt_id,
                   'Campaign' as src_type
            LIMIT 200
        """,
        "template": "The campaign {src} is attributed to threat actor {tgt}",
    },
    "SAME_AS": {
        "cypher": """
            MATCH (a)-[:SAME_AS]->(b)
            WHERE a.name IS NOT NULL AND b.name IS NOT NULL
            RETURN a.name as src, b.name as tgt, '' as tgt_id,
                   labels(a)[0] as src_type
            LIMIT 100
        """,
        "template": "{src} is the same entity as {tgt} in the MITRE graph",
    },
    "MAPS_TO": {
        "cypher": """
            MATCH (v)-[:MAPS_TO]->(t:Technique)
            WHERE v.name IS NOT NULL AND t.name IS NOT NULL
            RETURN v.name as src, t.name as tgt, t.mitre_id as tgt_id,
                   labels(v)[0] as src_type
            LIMIT 100
        """,
        "template": "{src} maps to MITRE technique {tgt} ({tgt_id})",
    },
}


def _get_2hop_subgraph(client: Neo4jClient, entity_name: str) -> str:
    """Retrieve 2-hop neighborhood as text triples."""
    rows = client.run(
        """
        MATCH (seed {name: $name})
        MATCH (seed)-[r1]-(n1)
        OPTIONAL MATCH (n1)-[r2]-(n2)
        WHERE n2 <> seed
        RETURN
          seed.name as s,
          type(r1) as r1_type,
          coalesce(n1.name, n1.value, n1.mitre_id) as n1_name,
          labels(n1)[0] as n1_label,
          type(r2) as r2_type,
          coalesce(n2.name, n2.value, n2.mitre_id) as n2_name,
          labels(n2)[0] as n2_label
        LIMIT 60
        """,
        {"name": entity_name},
    )

    if not rows:
        return f"[No subgraph found for entity: {entity_name}]"

    lines = set()
    for r in rows:
        if r.get("n1_name"):
            lines.add(f"({r['s']}) -[{r['r1_type']}]-> ({r['n1_name']} :{r['n1_label']})")
        if r.get("n2_name") and r.get("r2_type"):
            lines.add(f"({r['n1_name']}) -[{r['r2_type']}]-> ({r['n2_name']} :{r['n2_label']})")

    return "\n".join(sorted(lines)[:50])


def _judge_fact(client_openai: openai.OpenAI, fact: str, subgraph: str) -> dict:
    """Ask GPT-4o if the fact is inferable from the subgraph."""
    prompt = MINE1_PAPER_JUDGE_PROMPT.format(fact=fact, subgraph=subgraph)
    try:
        resp = client_openai.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=150,
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content)
    except Exception as e:
        return {"inferable": False, "reasoning": str(e), "confidence": "low"}


class MINE1PaperEvaluator:
    """
    Paper-style MINE1: % of ground-truth facts inferable from the KG.
    Comparable to: KGGen=66.07%, GraphRAG=47.80%, OpenIE=29.84%.
    """

    def __init__(self, neo4j_client: Neo4jClient, n_samples_per_rel: int = 30):
        self.client = neo4j_client
        self.openai_client = openai.OpenAI(api_key=settings.openai_api_key)
        self.n_samples = n_samples_per_rel

    def _sample_facts(self, rel_type: str) -> list[dict]:
        """Sample ground-truth facts for a relationship type."""
        config = FACT_TEMPLATES[rel_type]
        rows = self.client.run(config["cypher"])
        if not rows:
            return []

        sampled = random.sample(rows, min(self.n_samples, len(rows)))
        facts = []
        for r in sampled:
            statement = config["template"].format(
                src=r.get("src", ""),
                tgt=r.get("tgt", ""),
                tgt_id=r.get("tgt_id", ""),
            )
            facts.append({
                "rel_type": rel_type,
                "src": r.get("src", ""),
                "tgt": r.get("tgt", ""),
                "statement": statement,
            })
        return facts

    def evaluate_relation(self, rel_type: str) -> dict:
        """Evaluate MINE1 for a single relationship type."""
        facts = self._sample_facts(rel_type)
        if not facts:
            return {"rel_type": rel_type, "score_pct": 0.0, "n_evaluated": 0,
                    "n_inferable": 0, "per_fact": []}

        results = []
        for fact in facts:
            subgraph = _get_2hop_subgraph(self.client, fact["src"])
            judgment = _judge_fact(self.openai_client, fact["statement"], subgraph)
            inferable = bool(judgment.get("inferable", False))
            results.append({
                "fact": fact["statement"],
                "inferable": inferable,
                "reasoning": judgment.get("reasoning", ""),
                "confidence": judgment.get("confidence", ""),
            })

        n_inferable = sum(1 for r in results if r["inferable"])
        score_pct = (n_inferable / len(results)) * 100 if results else 0.0

        return {
            "rel_type": rel_type,
            "score_pct": round(score_pct, 2),
            "n_evaluated": len(results),
            "n_inferable": n_inferable,
            "per_fact": results,
        }

    def run_all(self, rel_types: list[str] | None = None) -> dict:
        """Run MINE1 across all (or selected) relationship types."""
        if rel_types is None:
            rel_types = list(FACT_TEMPLATES.keys())

        print(f"\n[M5-MINE1-Paper] Evaluating {len(rel_types)} relationship types "
              f"({self.n_samples} samples each)...")
        print(f"[M5-MINE1-Paper] Methodology: 2-hop subgraph → GPT-4o binary judge")
        print(f"[M5-MINE1-Paper] Baseline (paper): KGGen=66.07%, GraphRAG=47.80%, OpenIE=29.84%\n")

        per_rel = {}
        all_scores = []

        for rel in rel_types:
            print(f"  Evaluating {rel} ({self.n_samples} facts)...")
            result = self.evaluate_relation(rel)
            per_rel[rel] = result
            if result["n_evaluated"] > 0:
                all_scores.append(result["score_pct"])
            print(f"    → {result['score_pct']:.2f}%  "
                  f"({result['n_inferable']}/{result['n_evaluated']} inferable)")

        overall = sum(all_scores) / len(all_scores) if all_scores else 0.0

        print(f"\n[M5-MINE1-Paper] Overall MINE1 score: {overall:.2f}%")
        print(f"[M5-MINE1-Paper] Paper comparison: KGGen=66.07%, GraphRAG=47.80%, OpenIE=29.84%")

        return {
            "overall_pct": round(overall, 2),
            "per_relation": per_rel,
            "methodology": "2-hop subgraph retrieval + GPT-4o binary judge",
            "paper_baselines": {
                "KGGen": 66.07,
                "GraphRAG_paper": 47.80,
                "OpenIE": 29.84,
            },
        }

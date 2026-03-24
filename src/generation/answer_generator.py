import json
import openai
from src.config import settings


GENERATION_SYSTEM_PROMPT = """You are a senior cybersecurity threat intelligence analyst with expertise in MITRE ATT&CK, APT group attribution, and incident response.

Your task is to analyze the provided intelligence context and answer the analyst's question with precision and rigor.

RULES:
1. Cite every factual claim with [SOURCE: MITRE_STIX|REPORT:<doc_id>|GRAPH]
2. Distinguish VERIFIED (MITRE ATT&CK backed) from REPORTED (threat report-only) intelligence
3. Assign confidence to attribution claims based on evidence strength
4. Include evidence gaps — what you do NOT know is as important as what you do
5. Return ONLY valid JSON — no markdown code blocks, no preamble, no explanation

OUTPUT JSON SCHEMA (return exactly this structure):
{
  "summary": "Executive summary of findings in 2-3 sentences",
  "key_findings": [
    {
      "finding": "Specific finding statement",
      "source": "MITRE_STIX|REPORT:<doc_id>|GRAPH",
      "verified": true
    }
  ],
  "ttp_analysis": [
    {
      "technique_id": "T1498",
      "name": "Network Denial of Service",
      "tactic": "Impact",
      "actors_using": ["APT36", "Pakistan Cyber Force"],
      "evidence": "Evidence supporting this TTP attribution",
      "source": "MITRE_STIX|REPORT:<doc_id>"
    }
  ],
  "attribution": {
    "primary_actor": "Most likely threat actor name",
    "reasoning": "Detailed reasoning for primary attribution",
    "alternative_actors": [
      {
        "name": "Alternative actor",
        "reasoning": "Why this actor is a possibility"
      }
    ]
  },
  "mitigations": [
    {
      "mitre_id": "M1037",
      "name": "Filter Network Traffic",
      "priority": "critical|high|medium|low",
      "rationale": "Why this mitigation applies"
    }
  ],
  "evidence_gaps": [
    "What evidence is missing or would strengthen the analysis"
  ],
  "claims": [
    {
      "claim": "Specific verifiable claim",
      "source_type": "MITRE_STIX|REPORT_NLP|GRAPH|INFERRED",
      "source_id": "T1498|doc_id|relationship_id",
      "supporting_evidence": "Direct evidence quote or reference",
      "claim_id": "claim_001"
    }
  ]
}"""


class AnswerGenerator:

    def __init__(self):
        self.client = openai.OpenAI(api_key=settings.openai_api_key)

    def generate(self, query: str, context: str) -> dict:
        user_message = f"INTELLIGENCE CONTEXT:\n{context}\n\nANALYST QUESTION:\n{query}"

        for attempt in range(2):
            try:
                response = self.client.chat.completions.create(
                    model=settings.openai_model,
                    messages=[
                        {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.2,
                )
                raw_json = response.choices[0].message.content
                result = json.loads(raw_json)

                usage = response.usage
                print(
                    f"Answer generated. Tokens: {usage.prompt_tokens} prompt + "
                    f"{usage.completion_tokens} completion"
                )
                return result

            except (json.JSONDecodeError, Exception) as e:
                if attempt == 0:
                    user_message += f"\n\nPrevious attempt produced invalid JSON: {e}. Return ONLY valid JSON."
                else:
                    print(f"Answer generation failed: {e}")
                    return {
                        "summary": f"Error generating answer: {e}",
                        "key_findings": [],
                        "ttp_analysis": [],
                        "attribution": {"primary_actor": "Unknown", "reasoning": str(e), "alternative_actors": []},
                        "mitigations": [],
                        "evidence_gaps": ["Answer generation failed"],
                        "claims": [],
                    }

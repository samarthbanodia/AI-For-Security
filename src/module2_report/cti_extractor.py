"""
Module 2 - CTI Extractor
=========================
LLM-based Named Entity Recognition + Relationship Extraction for CTI reports.

Uses the full CtiErRe schema:
  7 entity types: TA, IS, AC, TO, MW, VUL, TOB
  20 relationship types following STIX conventions

Two-pass extraction per chunk:
  Pass 1: Entity extraction (all 7 types + IoCs + timeline + impact + attack steps)
  Pass 2: Relationship extraction using extracted entities as context
"""

import json
import time
import openai
from src.config import settings
from src.module2_report.cti_models import CTIChunkResult, CTIRelationship


# ─── System Prompts ───────────────────────────────────────────────────────────

CTI_ENTITY_SYSTEM_PROMPT = """You are an elite cybersecurity threat intelligence analyst with deep expertise in MITRE ATT&CK, STIX 2.1, APT attribution, and CTI report analysis.

Extract ALL cyber threat intelligence entities from the text with maximum precision.

ENTITY TYPES TO EXTRACT:

1. **threat_actors** (TA) - Groups or individuals conducting attacks:
   - name, aliases[], nation_state, motivation (espionage|financial|hacktivism|destructive|unknown), sophistication (minimal|intermediate|advanced|expert|unknown), confidence, evidence (exact quote)

2. **intrusion_sets** (IS) - Persistent adversary clusters / APT groups:
   - name, aliases[], description, attributed_actors[] (actor names linked to this IS), confidence, evidence

3. **attack_campaigns** (AC) - Named operations / campaigns:
   - name, aliases[], description, start_date (ISO), end_date (ISO), objective, confidence, evidence

4. **tools** (TO) - Legitimate tools used offensively:
   - name, aliases[], description, tool_type (rat|loader|dropper|c2|scanner|lateral|unknown), mitre_software_id (S-XXXX if known), confidence, evidence

5. **malware** (MW) - Malicious software:
   - name, aliases[], description, malware_type (trojan|backdoor|ransomware|worm|spyware|dropper|unknown), platforms[], mitre_software_id (S-XXXX if known), confidence, evidence

6. **vulnerabilities** (VUL) - Exploited vulnerabilities:
   - name (CVE ID preferred), cve_id (CVE-YYYY-NNNNN), cwe_id (CWE-NNN), description, cvss_score (float), affected_products[], mitre_technique_id (e.g. T1190), confidence, evidence

7. **threat_objects** (TOB) - Targets/victims:
   - name, object_type (organization|system|network|infrastructure|user), sector (government|military|financial|telecom|energy|healthcare|media|education|defense|other), country, domain, ip, criticality (critical|high|medium|low), confidence, evidence

8. **indicators** - IoCs:
   - type (ip|domain|hash|email|url|filename|registry|mutex), value, context, associated_malware[], associated_technique (T-ID), confidence

9. **attack_steps** - Steps in the attack chain (ordered):
   - sequence, technique_id (T-ID), technique_name, tactic (MITRE tactic), tool_or_malware, target, description, confidence

10. **timeline** - Key events with dates:
    - date (ISO or descriptive), event, confidence

11. **impact** - Quantified impact:
    - metric, value, unit, timestamp

CONFIDENCE SCALE:
- 0.90-1.00: Explicitly stated, unambiguous
- 0.70-0.89: Strongly implied or inferred
- 0.50-0.69: Moderately confident, circumstantial
- 0.25-0.49: Speculative, weak signal
- 0.00-0.24: Very uncertain

IMPORTANT:
- Extract ONLY what is present in the text. Do not invent entities.
- Prefer CVE IDs when vulnerabilities are mentioned.
- Map techniques to MITRE ATT&CK IDs when possible.
- Include exact quotes as evidence.

Return ONLY valid JSON (no markdown, no explanation):
{
  "chunk_id": "<provided>",
  "threat_actors": [...],
  "intrusion_sets": [...],
  "attack_campaigns": [...],
  "tools": [...],
  "malware": [...],
  "vulnerabilities": [...],
  "threat_objects": [...],
  "indicators": [...],
  "attack_steps": [...],
  "timeline": [...],
  "impact": [...],
  "relationships": []
}"""


CTI_RELATIONSHIP_SYSTEM_PROMPT = """You are a CTI analyst extracting directed relationships between entities.

VALID RELATIONSHIP TYPES (follow CtiErRe / STIX 2.1 conventions):
- TA uses {AC, TO, VUL, MW, TOB, IS}
- IS uses {AC, TO, VUL, MW}
- AC uses {TO, MW}
- MW uses {VUL}
- TO targets {VUL, TOB}
- IS targets {TOB}
- AC targets {TOB}
- MW targets {TOB}
- TA conducted AC (TA performed a specific campaign)
- TA deployed {TO, MW} (TA deployed a specific tool/malware)
- TA attributed_to IS (TA is attributed to an intrusion set)
- Indicator associated_with {MW, TO, AC, TA}

For each relationship provide:
- source_type: TA|IS|AC|TO|MW|VUL|TOB|Indicator
- source_name: exact entity name from extraction
- relationship: USES|TARGETS|CONDUCTED|DEPLOYED|ATTRIBUTED_TO|ASSOCIATED_WITH|EXPLOITS
- target_type: TA|IS|AC|TO|MW|VUL|TOB|Indicator
- target_name: exact entity name from extraction
- confidence: 0.0-1.0
- evidence_text: quote or paraphrase from text

Only extract relationships explicitly or strongly implied by the text.
Return ONLY JSON: {"relationships": [...]}"""


class CTIExtractor:
    """Two-pass LLM extractor for the full CtiErRe entity+relationship schema."""

    def __init__(self):
        self.client = openai.OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model

    def extract_entities(self, chunk: dict) -> CTIChunkResult:
        chunk_id = chunk["chunk_id"]
        text = chunk["text"]
        user_msg = f'chunk_id: {chunk_id}\n\nText:\n{text}'

        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": CTI_ENTITY_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.05,
                    max_tokens=4096,
                )
                data = json.loads(resp.choices[0].message.content)
                data["chunk_id"] = chunk_id
                result = CTIChunkResult(**data)
                print(
                    f"  Chunk {chunk_id}: "
                    f"{len(result.threat_actors)} TA, "
                    f"{len(result.intrusion_sets)} IS, "
                    f"{len(result.attack_campaigns)} AC, "
                    f"{len(result.tools)} TO, "
                    f"{len(result.malware)} MW, "
                    f"{len(result.vulnerabilities)} VUL, "
                    f"{len(result.threat_objects)} TOB, "
                    f"{len(result.indicators)} IoC"
                )
                return result
            except (json.JSONDecodeError, Exception) as e:
                if attempt < 2:
                    user_msg += f"\n\nPrevious attempt failed: {e}. Return only valid JSON."
                    time.sleep(1 + attempt)
                else:
                    print(f"  Warning: Chunk {chunk_id} entity extraction failed: {e}")
                    return CTIChunkResult(chunk_id=chunk_id)

    def extract_relationships(
        self, chunk: dict, entities: CTIChunkResult
    ) -> list[CTIRelationship]:
        user_msg = (
            f"Text excerpt:\n{chunk['text']}\n\n"
            f"Extracted entities:\n{entities.model_dump_json(indent=2)}"
        )
        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": CTI_RELATIONSHIP_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.05,
                    max_tokens=2048,
                )
                data = json.loads(resp.choices[0].message.content)
                rels_raw = data.get("relationships", [])
                if isinstance(rels_raw, list):
                    return [
                        CTIRelationship(**r)
                        for r in rels_raw
                        if isinstance(r, dict)
                    ]
                return []
            except Exception as e:
                if attempt < 2:
                    user_msg += f"\n\nError: {e}. Return JSON {{\"relationships\": [...]}}."
                    time.sleep(1 + attempt)
                else:
                    print(f"  Warning: Relationship extraction failed: {e}")
                    return []

    def process_chunk(self, chunk: dict) -> CTIChunkResult:
        entities = self.extract_entities(chunk)
        relationships = self.extract_relationships(chunk, entities)
        entities.relationships.extend(relationships)
        return entities

    def process_document(self, chunks: list[dict]) -> list[CTIChunkResult]:
        results = []
        for i, chunk in enumerate(chunks):
            print(f"  [M2] Processing chunk {i+1}/{len(chunks)}...")
            result = self.process_chunk(chunk)
            results.append(result)
            time.sleep(0.3)
        return results

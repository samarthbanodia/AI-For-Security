import json
import time
import openai

from src.config import settings
from src.ingest.report_models import ChunkExtractionResult, ExtractedRelationship


ENTITY_SYSTEM_PROMPT = """You are an expert cybersecurity threat intelligence analyst with deep knowledge of MITRE ATT&CK, nation-state APT groups, and cyber threat attribution.

Your task is to extract structured threat intelligence entities from a text excerpt from a threat report.

Extract the following entity types:

1. **threat_actors**: Groups, organizations, or individuals conducting cyber attacks.
   - name: Official/most common name
   - aliases: Alternative names or designations
   - nation_state: Country of attribution if mentioned (e.g., "Pakistan", "China")
   - motivation: espionage|financial|hacktivism|unknown
   - confidence: 0.9+ if explicitly named, 0.5-0.8 if inferred, <0.5 if speculative
   - evidence: Exact quote from the text supporting this attribution

2. **attack_types**: Types of cyber attacks or TTPs observed.
   - name: Attack type name (e.g., "DDoS", "Spear Phishing", "Website Defacement")
   - mitre_technique_id: MITRE ATT&CK technique ID if you can map it (e.g., T1498, T1566.001). Leave null if unsure.
   - mitre_tactic: MITRE tactic category (e.g., "Initial Access", "Impact", "Defense Evasion")
   - description: What the attack involved
   - confidence: Your confidence in the extraction

3. **targets**: Organizations, systems, or infrastructure targeted.
   - name: Target name
   - sector: government|military|financial|telecom|energy|healthcare|media|education|other
   - country: Country of the target (default: "India")
   - domain: Domain name or IP if mentioned
   - criticality: critical|high|medium|low
   - confidence: Your confidence

4. **indicators**: Technical indicators of compromise (IoCs).
   - type: ip|domain|hash|email|url
   - value: The actual indicator value
   - context: How it was used
   - confidence: Your confidence

5. **impact**: Quantified impact metrics.
   - metric: What was measured (e.g., "websites defaced", "data exfiltrated")
   - value: The number/amount
   - unit: The unit (e.g., "websites", "GB", "records")
   - timestamp: When this impact occurred (ISO format or descriptive)

6. **timeline**: Key events with dates.
   - date: Date string (ISO format preferred, or descriptive like "April 22, 2025")
   - event: What happened
   - confidence: Your confidence in the date/event

CONFIDENCE SCALE:
- 0.90-1.00: Explicitly stated in text with clear attribution
- 0.50-0.89: Strongly implied or inferred from context
- 0.25-0.49: Speculative or based on weak signals
- 0.00-0.24: Very uncertain, barely supported

Return ONLY valid JSON matching this exact schema. No markdown, no preamble, no explanation:
{
  "chunk_id": "<provided>",
  "threat_actors": [...],
  "attack_types": [...],
  "targets": [...],
  "indicators": [...],
  "impact": [...],
  "timeline": [],
  "relationships": []
}"""


RELATIONSHIP_SYSTEM_PROMPT = """You are a cybersecurity threat intelligence analyst extracting relationships between entities.

Given a text excerpt and a list of already-extracted entities, identify relationships between them.

Valid relationship types:
- CONDUCTED: ThreatActor -> Campaign/Attack
- USED_TECHNIQUE: ThreatActor/Campaign -> AttackType/Technique
- TARGETED: ThreatActor/Campaign -> Target
- DEPLOYED: ThreatActor -> Malware/Tool
- ASSOCIATED_WITH: Any entity -> Any entity (general association)

For each relationship provide:
- source_type: Type of source entity (ThreatActor|Campaign|Malware|Tool|AttackType)
- source_name: Name of source entity (must match an extracted entity name)
- relationship: One of the valid types above
- target_type: Type of target entity
- target_name: Name of target entity
- confidence: 0.0-1.0 based on how explicitly the relationship is stated
- evidence_text: Exact quote or paraphrase from the text supporting this relationship

Only output relationships clearly supported by the text. Do not invent relationships.
Return ONLY valid JSON as an array: [{"source_type": ..., ...}, ...]"""


class GPT4oExtractor:

    def __init__(self):
        self.client = openai.OpenAI(api_key=settings.openai_api_key)

    def extract_entities(self, chunk: dict) -> ChunkExtractionResult:
        chunk_id = chunk["chunk_id"]
        text = chunk["text"]

        user_message = f'chunk_id: {chunk_id}\n\nText:\n{text}'

        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model=settings.openai_model,
                    messages=[
                        {"role": "system", "content": ENTITY_SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.1,
                )
                raw_json = response.choices[0].message.content
                data = json.loads(raw_json)
                data["chunk_id"] = chunk_id
                result = ChunkExtractionResult(**data)
                print(
                    f"Chunk {chunk_id}: extracted {len(result.threat_actors)} actors, "
                    f"{len(result.attack_types)} techniques, {len(result.targets)} targets"
                )
                return result
            except (json.JSONDecodeError, Exception) as e:
                if attempt < 2:
                    user_message += f"\n\nPrevious attempt failed with: {e}. Please return valid JSON only."
                    time.sleep(1)
                else:
                    print(f"  Warning: Chunk {chunk_id} extraction failed after 3 attempts: {e}")
                    return ChunkExtractionResult(chunk_id=chunk_id)

    def extract_relationships(
        self, chunk: dict, entities: ChunkExtractionResult
    ) -> list[ExtractedRelationship]:
        entities_json = entities.model_dump_json(indent=2)
        user_message = (
            f"Text excerpt:\n{chunk['text']}\n\n"
            f"Extracted entities:\n{entities_json}"
        )

        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model=settings.openai_model,
                    messages=[
                        {"role": "system", "content": RELATIONSHIP_SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.1,
                )
                raw_json = response.choices[0].message.content
                data = json.loads(raw_json)
                # Handle both {"relationships": [...]} and direct array
                if isinstance(data, list):
                    rels = data
                elif "relationships" in data:
                    rels = data["relationships"]
                else:
                    rels = list(data.values())[0] if data else []
                return [ExtractedRelationship(**r) for r in rels if isinstance(r, dict)]
            except Exception as e:
                if attempt < 2:
                    user_message += f"\n\nError: {e}. Return a JSON object with key 'relationships' as an array."
                    time.sleep(1)
                else:
                    print(f"  Warning: Relationship extraction failed: {e}")
                    return []

    def process_document(self, chunks: list[dict]) -> list[ChunkExtractionResult]:
        results = []
        for i, chunk in enumerate(chunks):
            print(f"Processing chunk {i+1}/{len(chunks)}...")
            entities = self.extract_entities(chunk)
            relationships = self.extract_relationships(chunk, entities)
            entities.relationships.extend(relationships)
            results.append(entities)
            time.sleep(0.5)  # respect rate limits
        return results

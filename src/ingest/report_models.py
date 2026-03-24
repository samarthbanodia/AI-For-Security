from typing import Optional
from pydantic import BaseModel


class ExtractedThreatActor(BaseModel):
    name: str
    aliases: list[str] = []
    nation_state: Optional[str] = None
    motivation: str = "unknown"  # espionage|financial|hacktivism|unknown
    confidence: float
    evidence: str  # exact quote from text


class ExtractedAttackType(BaseModel):
    name: str
    mitre_technique_id: Optional[str] = None  # e.g. 'T1498'
    mitre_tactic: Optional[str] = None
    description: str
    confidence: float


class ExtractedTarget(BaseModel):
    name: str
    sector: str
    country: str = "India"
    domain: Optional[str] = None
    criticality: str = "medium"  # critical|high|medium|low
    confidence: float


class ExtractedIndicator(BaseModel):
    type: str  # ip|domain|hash|email|url
    value: str
    context: str
    confidence: float


class ExtractedImpact(BaseModel):
    metric: str
    value: str
    unit: str
    timestamp: Optional[str] = None


class ExtractedTimeline(BaseModel):
    date: str
    event: str
    confidence: float


class ExtractedRelationship(BaseModel):
    source_type: str
    source_name: str
    relationship: str  # CONDUCTED|USED_TECHNIQUE|TARGETED|DEPLOYED|ASSOCIATED_WITH
    target_type: str
    target_name: str
    confidence: float
    evidence_text: str


class ChunkExtractionResult(BaseModel):
    chunk_id: str
    threat_actors: list[ExtractedThreatActor] = []
    attack_types: list[ExtractedAttackType] = []
    targets: list[ExtractedTarget] = []
    indicators: list[ExtractedIndicator] = []
    impact: list[ExtractedImpact] = []
    timeline: list[ExtractedTimeline] = []
    relationships: list[ExtractedRelationship] = []

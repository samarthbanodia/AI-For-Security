"""
Module 2 - CTI Entity & Relationship Models
=============================================
Implements the full CtiErRe schema from:
  "Graph neural networks embedded with domain knowledge for cyber threat
   intelligence entity and relationship mining" (Liu et al., PeerJ CS 2025)

Entity types (7):
  TA  - ThreatActor       : Groups, individuals conducting attacks
  IS  - IntrusionSet      : Persistent adversary clusters (e.g., APT36)
  AC  - AttackCampaign    : Named attack operations / campaigns
  TO  - Tool              : Legitimate software used offensively
  MW  - Malware           : Malicious software / implants
  VUL - Vulnerability     : CVEs, vulnerabilities mentioned
  TOB - ThreatObject      : Targeted organizations, systems, infrastructure

Relationship types (20):
  TA  uses  {AC, TO, VUL, MW, TOB, IS}
  IS  uses  {AC, TO, VUL, MW}
  AC  uses  {TO, MW}
  MW  uses  {VUL}
  TO  targets  {VUL, TOB}
  IS/AC/MW  targets  {TOB}
  [Additional: CONDUCTED, DEPLOYED, ATTRIBUTED_TO, SAME_AS]

Plus extended fields for IoCs, impact, timeline.
"""

from typing import Optional
from pydantic import BaseModel, Field


# ─── Core Entity Models ───────────────────────────────────────────────────────

class CTIThreatActor(BaseModel):
    """TA - Threat Actor"""
    name: str
    aliases: list[str] = []
    nation_state: Optional[str] = None
    motivation: str = "unknown"          # espionage|financial|hacktivism|destructive|unknown
    sophistication: str = "unknown"      # minimal|intermediate|advanced|expert|unknown
    confidence: float = 0.7
    evidence: str = ""
    source_chunks: list[str] = []

class CTIIntrusionSet(BaseModel):
    """IS - Intrusion Set (persistent adversary cluster)"""
    name: str
    aliases: list[str] = []
    description: str = ""
    attributed_actors: list[str] = []   # names of ThreatActors attributed to this IS
    confidence: float = 0.7
    evidence: str = ""
    source_chunks: list[str] = []

class CTIAttackCampaign(BaseModel):
    """AC - Attack Campaign / Operation"""
    name: str
    aliases: list[str] = []
    description: str = ""
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    objective: str = ""
    confidence: float = 0.7
    evidence: str = ""
    source_chunks: list[str] = []

class CTITool(BaseModel):
    """TO - Tool used in attack"""
    name: str
    aliases: list[str] = []
    description: str = ""
    tool_type: str = "unknown"           # rat|loader|dropper|c2|scanner|lateral|unknown
    mitre_software_id: Optional[str] = None   # S-ID if known
    confidence: float = 0.7
    evidence: str = ""
    source_chunks: list[str] = []

class CTIMalware(BaseModel):
    """MW - Malware"""
    name: str
    aliases: list[str] = []
    description: str = ""
    malware_type: str = "unknown"        # trojan|backdoor|ransomware|worm|spyware|unknown
    platforms: list[str] = []
    mitre_software_id: Optional[str] = None
    confidence: float = 0.7
    evidence: str = ""
    source_chunks: list[str] = []

class CTIVulnerability(BaseModel):
    """VUL - Vulnerability"""
    name: str                            # CVE-YYYY-NNNNN or descriptive name
    cve_id: Optional[str] = None
    cwe_id: Optional[str] = None
    description: str = ""
    cvss_score: Optional[float] = None
    affected_products: list[str] = []
    mitre_technique_id: Optional[str] = None   # technique that exploits this
    confidence: float = 0.7
    evidence: str = ""
    source_chunks: list[str] = []

class CTIThreatObject(BaseModel):
    """TOB - Threat Object (target)"""
    name: str
    object_type: str = "organization"   # organization|system|network|infrastructure|user
    sector: str = "unknown"             # government|military|financial|telecom|energy|...
    country: str = ""
    domain: Optional[str] = None
    ip: Optional[str] = None
    criticality: str = "medium"         # critical|high|medium|low
    confidence: float = 0.7
    evidence: str = ""
    source_chunks: list[str] = []


# ─── IoC Model ───────────────────────────────────────────────────────────────

class CTIIndicator(BaseModel):
    """Indicator of Compromise"""
    type: str                            # ip|domain|hash|email|url|filename|registry|mutex
    value: str
    context: str = ""
    associated_malware: list[str] = []
    associated_technique: Optional[str] = None
    confidence: float = 0.7
    source_chunks: list[str] = []

class CTIImpact(BaseModel):
    metric: str
    value: str
    unit: str = ""
    timestamp: Optional[str] = None

class CTITimelineEvent(BaseModel):
    date: str
    event: str
    confidence: float = 0.7

class CTIAttackStep(BaseModel):
    """Single step in an attack chain linking technique → malware/tool → target"""
    sequence: int = 0
    technique_id: Optional[str] = None
    technique_name: str = ""
    tactic: str = ""
    tool_or_malware: Optional[str] = None
    target: Optional[str] = None
    description: str = ""
    confidence: float = 0.7


# ─── Relationship Model ───────────────────────────────────────────────────────

class CTIRelationship(BaseModel):
    """Directed relationship between two CTI entities."""
    source_type: str    # TA|IS|AC|TO|MW|VUL|TOB|Indicator
    source_name: str
    relationship: str   # USES|TARGETS|CONDUCTED|DEPLOYED|ATTRIBUTED_TO|SAME_AS|EXPLOITS|ASSOCIATED_WITH
    target_type: str
    target_name: str
    confidence: float = 0.7
    evidence_text: str = ""
    source_doc: str = ""


# ─── Full per-chunk extraction result ────────────────────────────────────────

class CTIChunkResult(BaseModel):
    """Extraction result for a single chunk."""
    chunk_id: str
    threat_actors: list[CTIThreatActor] = []
    intrusion_sets: list[CTIIntrusionSet] = []
    attack_campaigns: list[CTIAttackCampaign] = []
    tools: list[CTITool] = []
    malware: list[CTIMalware] = []
    vulnerabilities: list[CTIVulnerability] = []
    threat_objects: list[CTIThreatObject] = []
    indicators: list[CTIIndicator] = []
    attack_steps: list[CTIAttackStep] = []
    timeline: list[CTITimelineEvent] = []
    impact: list[CTIImpact] = []
    relationships: list[CTIRelationship] = []


# ─── Aggregated document result ───────────────────────────────────────────────

class CTIDocumentGraph(BaseModel):
    """Fully aggregated CTI graph for a document."""
    doc_id: str
    doc_title: str = ""
    source_file: str = ""
    threat_actors: list[CTIThreatActor] = []
    intrusion_sets: list[CTIIntrusionSet] = []
    attack_campaigns: list[CTIAttackCampaign] = []
    tools: list[CTITool] = []
    malware: list[CTIMalware] = []
    vulnerabilities: list[CTIVulnerability] = []
    threat_objects: list[CTIThreatObject] = []
    indicators: list[CTIIndicator] = []
    attack_steps: list[CTIAttackStep] = []
    timeline: list[CTITimelineEvent] = []
    impact: list[CTIImpact] = []
    relationships: list[CTIRelationship] = []

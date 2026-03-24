"""
Module 1 - MITRE ATT&CK Knowledge Graph Schema
================================================
Full ontology based on ATT&CK-KG paper (Kurniawan et al.) + STIX 2.1 + CVE/CWE/CAPEC extensions.

Node Labels (Neo4j):
  Tactic             - High-level adversary goals (TA0001 ... TA0043)
  Technique          - How adversaries achieve tactics (T1059, T1059.001, ...)
  SubTechnique       - Alias for Technique with is_subtechnique=True
  ThreatActor        - APT groups / intrusion sets (G0001 ...)
  Malware            - Malicious software (S0001 ...)
  Tool               - Legitimate tools abused (S0002 ...)
  Mitigation         - Defensive measures (M1001 ...)
  Campaign           - Named campaigns (C0001 ...)
  DataSource         - Detection data sources (DS0001 ...)
  DataComponent      - Sub-component of a data source
  CVE                - Vulnerabilities (CVE-YYYY-NNNN)
  CWE                - Weakness types (CWE-NNN)
  CAPEC              - Attack patterns (CAPEC-NNN)
  Platform           - OS/tech platform (Windows, Linux, ...)

Edge Types (Neo4j):
  BELONGS_TO         - Technique -> Tactic
  HAS_SUBTECHNIQUE   - Technique -> Technique (subtechnique)
  USES               - ThreatActor/Campaign/Malware -> Technique/Tool/Malware
  MITIGATES          - Mitigation -> Technique
  ATTRIBUTED_TO      - Campaign -> ThreatActor
  DETECTS            - DataComponent -> Technique
  EXPLOITS           - CVE -> Technique (technique that exploits this CVE)
  PATTERNS           - CAPEC -> Technique (attack pattern maps to technique)
  WEAKENS            - CWE -> CVE (CWE that leads to CVE)
  HAS_DATASOURCE     - Technique -> DataSource
  HAS_COMPONENT      - DataSource -> DataComponent
  TARGETS_PLATFORM   - Technique -> Platform
"""

from pydantic import BaseModel, Field
from typing import Optional


# ─── Node Models ─────────────────────────────────────────────────────────────

class TacticNode(BaseModel):
    mitre_id: str
    name: str
    shortname: str
    description: str = ""
    url: str = ""
    source: str = "MITRE_STIX"

class TechniqueNode(BaseModel):
    mitre_id: str
    name: str
    description: str = ""
    is_subtechnique: bool = False
    parent_mitre_id: Optional[str] = None
    platforms: list[str] = []
    data_sources: list[str] = []
    detection_guidance: str = ""
    tactic_ids: list[str] = []         # kill-chain phase shortnames
    permissions_required: list[str] = []
    defense_bypassed: list[str] = []
    url: str = ""
    source: str = "MITRE_STIX"

class ThreatActorNode(BaseModel):
    mitre_id: str
    name: str
    aliases: list[str] = []
    description: str = ""
    country: str = ""
    motivation: str = ""
    url: str = ""
    source: str = "MITRE_STIX"

class MalwareNode(BaseModel):
    mitre_id: str
    name: str
    aliases: list[str] = []
    platforms: list[str] = []
    description: str = ""
    malware_types: list[str] = []
    url: str = ""
    source: str = "MITRE_STIX"

class ToolNode(BaseModel):
    mitre_id: str
    name: str
    aliases: list[str] = []
    description: str = ""
    platforms: list[str] = []
    url: str = ""
    source: str = "MITRE_STIX"

class MitigationNode(BaseModel):
    mitre_id: str
    name: str
    description: str = ""
    url: str = ""
    source: str = "MITRE_STIX"

class CampaignNode(BaseModel):
    mitre_id: str
    name: str
    aliases: list[str] = []
    description: str = ""
    first_seen: str = ""
    last_seen: str = ""
    url: str = ""
    source: str = "MITRE_STIX"

class DataSourceNode(BaseModel):
    mitre_id: str
    name: str
    description: str = ""
    platforms: list[str] = []
    url: str = ""
    source: str = "MITRE_STIX"

class DataComponentNode(BaseModel):
    mitre_id: str
    name: str
    description: str = ""
    parent_data_source: str = ""
    source: str = "MITRE_STIX"

class CVENode(BaseModel):
    cve_id: str                          # CVE-YYYY-NNNNN
    description: str = ""
    cvss_score: float = 0.0
    cvss_vector: str = ""
    severity: str = ""                   # LOW/MEDIUM/HIGH/CRITICAL
    published_date: str = ""
    cwe_ids: list[str] = []
    affected_products: list[str] = []
    source: str = "NVD"

class CWENode(BaseModel):
    cwe_id: str                          # CWE-NNN
    name: str = ""
    description: str = ""
    source: str = "MITRE_CWE"

class CAPECNode(BaseModel):
    capec_id: str                        # CAPEC-NNN
    name: str = ""
    description: str = ""
    related_techniques: list[str] = []   # MITRE technique IDs
    source: str = "MITRE_CAPEC"

class PlatformNode(BaseModel):
    name: str                            # Windows, Linux, macOS, ...


# ─── Relationship Models ─────────────────────────────────────────────────────

class MitreRelationshipRecord(BaseModel):
    rel_id: str
    rel_type: str
    source_mitre_id: str
    target_mitre_id: str
    description: str = ""
    confidence: float = 0.97
    source: str = "MITRE_STIX"


# ─── Full parsed bundle ───────────────────────────────────────────────────────

class MitreParsedBundle(BaseModel):
    tactics: list[TacticNode] = []
    techniques: list[TechniqueNode] = []
    threat_actors: list[ThreatActorNode] = []
    malware: list[MalwareNode] = []
    tools: list[ToolNode] = []
    mitigations: list[MitigationNode] = []
    campaigns: list[CampaignNode] = []
    data_sources: list[DataSourceNode] = []
    data_components: list[DataComponentNode] = []
    relationships: list[MitreRelationshipRecord] = []
    cves: list[CVENode] = []
    cwes: list[CWENode] = []
    capecs: list[CAPECNode] = []

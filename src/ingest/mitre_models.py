from typing import Optional
from pydantic import BaseModel, ConfigDict


class MitreTactic(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mitre_id: str
    name: str
    shortname: str = ""
    description: str = ""
    url: str = ""
    source: str = "MITRE_STIX"


class MitreTechnique(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mitre_id: str
    name: str
    description: str = ""
    is_subtechnique: bool = False
    parent_mitre_id: Optional[str] = None
    platforms: list[str] = []
    data_sources: list[str] = []
    detection_guidance: str = ""
    tactic_ids: list[str] = []
    source: str = "MITRE_STIX"


class MitreThreatActor(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mitre_id: str
    name: str
    aliases: list[str] = []
    description: str = ""
    source: str = "MITRE_STIX"


class MitreMalware(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mitre_id: str
    name: str
    aliases: list[str] = []
    platforms: list[str] = []
    description: str = ""
    source: str = "MITRE_STIX"


class MitreTool(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mitre_id: str
    name: str
    aliases: list[str] = []
    description: str = ""
    source: str = "MITRE_STIX"


class MitreMitigation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mitre_id: str
    name: str
    description: str = ""
    source: str = "MITRE_STIX"


class MitreCampaign(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mitre_id: str
    name: str
    aliases: list[str] = []
    description: str = ""
    source: str = "MITRE_STIX"


class MitreRelationship(BaseModel):
    model_config = ConfigDict(extra="ignore")

    rel_id: str
    rel_type: str
    source_mitre_id: str
    target_mitre_id: str
    description: Optional[str] = ""
    source: str = "MITRE_STIX"

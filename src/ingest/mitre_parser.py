from mitreattack.stix20 import MitreAttackData

from src.ingest.mitre_models import (
    MitreTactic, MitreTechnique, MitreThreatActor,
    MitreMalware, MitreTool, MitreMitigation,
    MitreCampaign, MitreRelationship
)


def _is_valid(obj: dict) -> bool:
    return not obj.get("revoked", False) and not obj.get("x_mitre_deprecated", False)


def _get_external_id(obj: dict) -> str:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack":
            return ref.get("external_id", "")
    return ""


def _get_url(obj: dict) -> str:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack":
            return ref.get("url", "")
    return ""


class MitreStixParser:
    def __init__(self, stix_path: str):
        print(f"Loading MITRE ATT&CK STIX bundle from {stix_path}...")
        self.data = MitreAttackData(stix_path)
        self._stix_to_ext: dict[str, str] = {}  # stix_id -> mitre_id
        self._build_id_lookup()

    def _build_id_lookup(self):
        for obj_type in ["attack-pattern", "intrusion-set", "malware", "tool",
                         "course-of-action", "campaign", "x-mitre-tactic"]:
            for obj in self.data.get_objects_by_type(obj_type):
                ext_id = _get_external_id(obj)
                if ext_id:
                    self._stix_to_ext[obj["id"]] = ext_id

    def parse_tactics(self) -> list[MitreTactic]:
        tactics = []
        for obj in self.data.get_tactics():
            if not _is_valid(obj):
                continue
            mitre_id = _get_external_id(obj)
            if not mitre_id:
                continue
            tactics.append(MitreTactic(
                mitre_id=mitre_id,
                name=obj.get("name", ""),
                shortname=obj.get("x_mitre_shortname", ""),
                description=obj.get("description", "") or "",
                url=_get_url(obj),
            ))
        print(f"  Parsed {len(tactics)} tactics")
        return tactics

    def parse_techniques(self) -> list[MitreTechnique]:
        # Build subtechnique parent mapping
        sub_parent_map: dict[str, str] = {}
        for rel in self.data.get_objects_by_type("relationship"):
            if rel.get("relationship_type") == "subtechnique-of" and _is_valid(rel):
                src_ext = self._stix_to_ext.get(rel["source_ref"], "")
                tgt_ext = self._stix_to_ext.get(rel["target_ref"], "")
                if src_ext and tgt_ext:
                    sub_parent_map[src_ext] = tgt_ext

        techniques = []
        for obj in self.data.get_techniques(include_subtechniques=True):
            if not _is_valid(obj):
                continue
            mitre_id = _get_external_id(obj)
            if not mitre_id:
                continue
            is_sub = bool(obj.get("x_mitre_is_subtechnique", False))
            parent_id = sub_parent_map.get(mitre_id) if is_sub else None

            tactic_ids = []
            for kcp in obj.get("kill_chain_phases", []):
                if kcp.get("kill_chain_name") == "mitre-attack":
                    tactic_ids.append(kcp["phase_name"])

            techniques.append(MitreTechnique(
                mitre_id=mitre_id,
                name=obj.get("name", ""),
                description=obj.get("description", "") or "",
                is_subtechnique=is_sub,
                parent_mitre_id=parent_id,
                platforms=list(obj.get("x_mitre_platforms", []) or []),
                data_sources=list(obj.get("x_mitre_data_sources", []) or []),
                detection_guidance=obj.get("x_mitre_detection", "") or "",
                tactic_ids=tactic_ids,
            ))
        print(f"  Parsed {len(techniques)} techniques (including sub-techniques)")
        return techniques

    def parse_threat_actors(self) -> list[MitreThreatActor]:
        actors = []
        for obj in self.data.get_groups():
            if not _is_valid(obj):
                continue
            mitre_id = _get_external_id(obj)
            if not mitre_id:
                continue
            actors.append(MitreThreatActor(
                mitre_id=mitre_id,
                name=obj.get("name", ""),
                aliases=list(obj.get("aliases", []) or []),
                description=obj.get("description", "") or "",
            ))
        print(f"  Parsed {len(actors)} threat actors")
        return actors

    def parse_malware(self) -> list[MitreMalware]:
        malware_list = []
        for obj in self.data.get_software():
            if obj.get("type") != "malware":
                continue
            if not _is_valid(obj):
                continue
            mitre_id = _get_external_id(obj)
            if not mitre_id:
                continue
            malware_list.append(MitreMalware(
                mitre_id=mitre_id,
                name=obj.get("name", ""),
                aliases=list(obj.get("x_mitre_aliases", []) or []),
                platforms=list(obj.get("x_mitre_platforms", []) or []),
                description=obj.get("description", "") or "",
            ))
        print(f"  Parsed {len(malware_list)} malware")
        return malware_list

    def parse_tools(self) -> list[MitreTool]:
        tools = []
        for obj in self.data.get_software():
            if obj.get("type") != "tool":
                continue
            if not _is_valid(obj):
                continue
            mitre_id = _get_external_id(obj)
            if not mitre_id:
                continue
            tools.append(MitreTool(
                mitre_id=mitre_id,
                name=obj.get("name", ""),
                aliases=list(obj.get("x_mitre_aliases", []) or []),
                description=obj.get("description", "") or "",
            ))
        print(f"  Parsed {len(tools)} tools")
        return tools

    def parse_mitigations(self) -> list[MitreMitigation]:
        mitigations = []
        for obj in self.data.get_mitigations():
            if not _is_valid(obj):
                continue
            mitre_id = _get_external_id(obj)
            if not mitre_id:
                continue
            mitigations.append(MitreMitigation(
                mitre_id=mitre_id,
                name=obj.get("name", ""),
                description=obj.get("description", "") or "",
            ))
        print(f"  Parsed {len(mitigations)} mitigations")
        return mitigations

    def parse_campaigns(self) -> list[MitreCampaign]:
        campaigns = []
        try:
            for obj in self.data.get_campaigns():
                if not _is_valid(obj):
                    continue
                mitre_id = _get_external_id(obj)
                if not mitre_id:
                    continue
                campaigns.append(MitreCampaign(
                    mitre_id=mitre_id,
                    name=obj.get("name", ""),
                    aliases=list(obj.get("aliases", []) or []),
                    description=obj.get("description", "") or "",
                ))
        except Exception as e:
            print(f"  Warning (campaigns): {e}")
        print(f"  Parsed {len(campaigns)} campaigns")
        return campaigns

    def parse_relationships(self) -> list[MitreRelationship]:
        relationships = []
        for obj in self.data.get_objects_by_type("relationship"):
            if not _is_valid(obj):
                continue
            src_ext = self._stix_to_ext.get(obj.get("source_ref", ""), "")
            tgt_ext = self._stix_to_ext.get(obj.get("target_ref", ""), "")
            if not src_ext or not tgt_ext:
                continue
            relationships.append(MitreRelationship(
                rel_id=obj["id"],
                rel_type=obj.get("relationship_type", ""),
                source_mitre_id=src_ext,
                target_mitre_id=tgt_ext,
                description=obj.get("description", "") or "",
            ))
        print(f"  Parsed {len(relationships)} relationships")
        return relationships

    def parse_all(self) -> dict:
        print("\n=== Parsing MITRE ATT&CK STIX Bundle ===")
        result = {
            "tactics": self.parse_tactics(),
            "techniques": self.parse_techniques(),
            "threat_actors": self.parse_threat_actors(),
            "malware": self.parse_malware(),
            "tools": self.parse_tools(),
            "mitigations": self.parse_mitigations(),
            "campaigns": self.parse_campaigns(),
            "relationships": self.parse_relationships(),
        }
        print("\nParsing complete.")
        return result

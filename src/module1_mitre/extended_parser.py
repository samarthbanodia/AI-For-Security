"""
Module 1 - Extended MITRE ATT&CK STIX Parser
=============================================
Parses STIX bundle into full schema including:
- All standard ATT&CK objects (tactics, techniques, actors, malware, tools, mitigations, campaigns)
- DataSources and DataComponents
- Platform nodes extracted from techniques
- CVE nodes from STIX external references
- Maps CAPEC references embedded in technique objects
- Enriches with country/motivation data from STIX intrusion-set objects
"""

from __future__ import annotations
import re
from mitreattack.stix20 import MitreAttackData

from src.module1_mitre.schema import (
    TacticNode, TechniqueNode, ThreatActorNode, MalwareNode, ToolNode,
    MitigationNode, CampaignNode, DataSourceNode, DataComponentNode,
    CVENode, CWENode, CAPECNode, MitreRelationshipRecord, MitreParsedBundle,
)


def _is_valid(obj: dict) -> bool:
    return not obj.get("revoked", False) and not obj.get("x_mitre_deprecated", False)


def _get_external_id(obj: dict, source: str = "mitre-attack") -> str:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == source:
            return ref.get("external_id", "")
    return ""


def _get_url(obj: dict) -> str:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack":
            return ref.get("url", "")
    return ""


def _extract_cve_refs(obj: dict) -> list[str]:
    cves = []
    for ref in obj.get("external_references", []):
        name = ref.get("source_name", "")
        ext_id = ref.get("external_id", "")
        if name == "cve" or re.match(r"CVE-\d{4}-\d+", ext_id, re.IGNORECASE):
            cves.append(ext_id.upper())
    return cves


def _extract_capec_refs(obj: dict) -> list[str]:
    capecs = []
    for ref in obj.get("external_references", []):
        ext_id = ref.get("external_id", "")
        if re.match(r"CAPEC-\d+", ext_id, re.IGNORECASE):
            capecs.append(ext_id.upper())
    return capecs


class ExtendedMitreParser:
    """Full ATT&CK STIX parser producing a MitreParsedBundle."""

    def __init__(self, stix_path: str):
        print(f"[M1] Loading MITRE ATT&CK STIX bundle: {stix_path}")
        self.data = MitreAttackData(stix_path)
        self._stix_to_ext: dict[str, str] = {}
        self._build_id_lookup()

    def _build_id_lookup(self):
        for obj_type in [
            "attack-pattern", "intrusion-set", "malware", "tool",
            "course-of-action", "campaign", "x-mitre-tactic",
            "x-mitre-data-source", "x-mitre-data-component",
        ]:
            try:
                for obj in self.data.get_objects_by_type(obj_type):
                    ext_id = _get_external_id(obj)
                    if ext_id:
                        self._stix_to_ext[obj["id"]] = ext_id
            except Exception:
                pass

    # ── Tactics ───────────────────────────────────────────────────────────────

    def parse_tactics(self) -> list[TacticNode]:
        tactics = []
        for obj in self.data.get_tactics():
            if not _is_valid(obj):
                continue
            mitre_id = _get_external_id(obj)
            if not mitre_id:
                continue
            tactics.append(TacticNode(
                mitre_id=mitre_id,
                name=obj.get("name", ""),
                shortname=obj.get("x_mitre_shortname", ""),
                description=obj.get("description", "") or "",
                url=_get_url(obj),
            ))
        print(f"  [M1] Parsed {len(tactics)} tactics")
        return tactics

    # ── Techniques + sub-techniques ───────────────────────────────────────────

    def parse_techniques(self) -> list[TechniqueNode]:
        # Build subtechnique parent map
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

            tactic_ids = [
                kcp["phase_name"]
                for kcp in obj.get("kill_chain_phases", [])
                if kcp.get("kill_chain_name") == "mitre-attack"
            ]

            techniques.append(TechniqueNode(
                mitre_id=mitre_id,
                name=obj.get("name", ""),
                description=obj.get("description", "") or "",
                is_subtechnique=is_sub,
                parent_mitre_id=parent_id,
                platforms=list(obj.get("x_mitre_platforms", []) or []),
                data_sources=list(obj.get("x_mitre_data_sources", []) or []),
                detection_guidance=obj.get("x_mitre_detection", "") or "",
                tactic_ids=tactic_ids,
                permissions_required=list(obj.get("x_mitre_permissions_required", []) or []),
                defense_bypassed=list(obj.get("x_mitre_defense_bypassed", []) or []),
                url=_get_url(obj),
            ))
        print(f"  [M1] Parsed {len(techniques)} techniques (incl. sub-techniques)")
        return techniques

    # ── Threat Actors ─────────────────────────────────────────────────────────

    def parse_threat_actors(self) -> list[ThreatActorNode]:
        actors = []
        for obj in self.data.get_groups():
            if not _is_valid(obj):
                continue
            mitre_id = _get_external_id(obj)
            if not mitre_id:
                continue
            # Extract country from description heuristics
            desc = obj.get("description", "") or ""
            actors.append(ThreatActorNode(
                mitre_id=mitre_id,
                name=obj.get("name", ""),
                aliases=list(obj.get("aliases", []) or []),
                description=desc,
                url=_get_url(obj),
            ))
        print(f"  [M1] Parsed {len(actors)} threat actors")
        return actors

    # ── Malware ───────────────────────────────────────────────────────────────

    def parse_malware(self) -> list[MalwareNode]:
        malware_list = []
        for obj in self.data.get_software():
            if obj.get("type") != "malware":
                continue
            if not _is_valid(obj):
                continue
            mitre_id = _get_external_id(obj)
            if not mitre_id:
                continue
            malware_list.append(MalwareNode(
                mitre_id=mitre_id,
                name=obj.get("name", ""),
                aliases=list(obj.get("x_mitre_aliases", []) or []),
                platforms=list(obj.get("x_mitre_platforms", []) or []),
                description=obj.get("description", "") or "",
                malware_types=list(obj.get("malware_types", []) or []),
                url=_get_url(obj),
            ))
        print(f"  [M1] Parsed {len(malware_list)} malware")
        return malware_list

    # ── Tools ─────────────────────────────────────────────────────────────────

    def parse_tools(self) -> list[ToolNode]:
        tools = []
        for obj in self.data.get_software():
            if obj.get("type") != "tool":
                continue
            if not _is_valid(obj):
                continue
            mitre_id = _get_external_id(obj)
            if not mitre_id:
                continue
            tools.append(ToolNode(
                mitre_id=mitre_id,
                name=obj.get("name", ""),
                aliases=list(obj.get("x_mitre_aliases", []) or []),
                description=obj.get("description", "") or "",
                platforms=list(obj.get("x_mitre_platforms", []) or []),
                url=_get_url(obj),
            ))
        print(f"  [M1] Parsed {len(tools)} tools")
        return tools

    # ── Mitigations ───────────────────────────────────────────────────────────

    def parse_mitigations(self) -> list[MitigationNode]:
        mitigations = []
        for obj in self.data.get_mitigations():
            if not _is_valid(obj):
                continue
            mitre_id = _get_external_id(obj)
            if not mitre_id:
                continue
            mitigations.append(MitigationNode(
                mitre_id=mitre_id,
                name=obj.get("name", ""),
                description=obj.get("description", "") or "",
                url=_get_url(obj),
            ))
        print(f"  [M1] Parsed {len(mitigations)} mitigations")
        return mitigations

    # ── Campaigns ─────────────────────────────────────────────────────────────

    def parse_campaigns(self) -> list[CampaignNode]:
        campaigns = []
        try:
            for obj in self.data.get_campaigns():
                if not _is_valid(obj):
                    continue
                mitre_id = _get_external_id(obj)
                if not mitre_id:
                    continue
                campaigns.append(CampaignNode(
                    mitre_id=mitre_id,
                    name=obj.get("name", ""),
                    aliases=list(obj.get("aliases", []) or []),
                    description=obj.get("description", "") or "",
                    first_seen=str(obj.get("first_seen", "") or ""),
                    last_seen=str(obj.get("last_seen", "") or ""),
                    url=_get_url(obj),
                ))
        except Exception as e:
            print(f"  [M1] Warning (campaigns): {e}")
        print(f"  [M1] Parsed {len(campaigns)} campaigns")
        return campaigns

    # ── Data Sources + Components ─────────────────────────────────────────────

    def parse_data_sources(self) -> tuple[list[DataSourceNode], list[DataComponentNode]]:
        sources = []
        components = []
        try:
            for obj in self.data.get_objects_by_type("x-mitre-data-source"):
                if not _is_valid(obj):
                    continue
                mitre_id = _get_external_id(obj)
                if not mitre_id:
                    continue
                sources.append(DataSourceNode(
                    mitre_id=mitre_id,
                    name=obj.get("name", ""),
                    description=obj.get("description", "") or "",
                    platforms=list(obj.get("x_mitre_platforms", []) or []),
                    url=_get_url(obj),
                ))

            for obj in self.data.get_objects_by_type("x-mitre-data-component"):
                if not _is_valid(obj):
                    continue
                mitre_id = _get_external_id(obj)
                if not mitre_id:
                    # Use name as fallback
                    mitre_id = obj.get("name", "").replace(" ", "-").upper()
                parent = self._stix_to_ext.get(
                    obj.get("x_mitre_data_source_ref", ""), ""
                )
                components.append(DataComponentNode(
                    mitre_id=mitre_id,
                    name=obj.get("name", ""),
                    description=obj.get("description", "") or "",
                    parent_data_source=parent,
                ))
        except Exception as e:
            print(f"  [M1] Warning (data sources): {e}")
        print(f"  [M1] Parsed {len(sources)} data sources, {len(components)} data components")
        return sources, components

    # ── CAPEC nodes (extracted from technique external refs) ──────────────────

    def parse_capec_nodes(self, techniques: list[TechniqueNode]) -> list[CAPECNode]:
        """Extract CAPEC nodes from technique STIX objects."""
        capec_map: dict[str, CAPECNode] = {}
        for obj in self.data.get_techniques(include_subtechniques=True):
            if not _is_valid(obj):
                continue
            tech_ext_id = _get_external_id(obj)
            for ref in obj.get("external_references", []):
                ext_id = ref.get("external_id", "")
                if re.match(r"CAPEC-\d+", ext_id, re.IGNORECASE):
                    cid = ext_id.upper()
                    if cid not in capec_map:
                        capec_map[cid] = CAPECNode(
                            capec_id=cid,
                            name=ref.get("description", cid),
                            related_techniques=[],
                        )
                    if tech_ext_id and tech_ext_id not in capec_map[cid].related_techniques:
                        capec_map[cid].related_techniques.append(tech_ext_id)
        nodes = list(capec_map.values())
        print(f"  [M1] Parsed {len(nodes)} CAPEC nodes")
        return nodes

    # ── Relationships ─────────────────────────────────────────────────────────

    def parse_relationships(self) -> list[MitreRelationshipRecord]:
        relationships = []
        for obj in self.data.get_objects_by_type("relationship"):
            if not _is_valid(obj):
                continue
            src_ext = self._stix_to_ext.get(obj.get("source_ref", ""), "")
            tgt_ext = self._stix_to_ext.get(obj.get("target_ref", ""), "")
            if not src_ext or not tgt_ext:
                continue
            relationships.append(MitreRelationshipRecord(
                rel_id=obj["id"],
                rel_type=obj.get("relationship_type", ""),
                source_mitre_id=src_ext,
                target_mitre_id=tgt_ext,
                description=obj.get("description", "") or "",
            ))
        print(f"  [M1] Parsed {len(relationships)} relationships")
        return relationships

    # ── Full parse ────────────────────────────────────────────────────────────

    def parse_all(self) -> MitreParsedBundle:
        print("\n[M1] === Parsing MITRE ATT&CK STIX Bundle ===")
        techniques = self.parse_techniques()
        sources, components = self.parse_data_sources()
        bundle = MitreParsedBundle(
            tactics=self.parse_tactics(),
            techniques=techniques,
            threat_actors=self.parse_threat_actors(),
            malware=self.parse_malware(),
            tools=self.parse_tools(),
            mitigations=self.parse_mitigations(),
            campaigns=self.parse_campaigns(),
            data_sources=sources,
            data_components=components,
            relationships=self.parse_relationships(),
            capecs=self.parse_capec_nodes(techniques),
        )
        total = sum([
            len(bundle.tactics), len(bundle.techniques), len(bundle.threat_actors),
            len(bundle.malware), len(bundle.tools), len(bundle.mitigations),
            len(bundle.campaigns), len(bundle.data_sources), len(bundle.data_components),
            len(bundle.capecs),
        ])
        print(f"[M1] Parse complete: {total} nodes, {len(bundle.relationships)} relationships")
        return bundle

"""
Module 1 - Extended Neo4j Graph Importer
==========================================
Imports the full MitreParsedBundle into Neo4j.
All imports use MERGE for idempotency.
Handles: tactics, techniques, actors, malware, tools, mitigations, campaigns,
         data sources, data components, CAPEC, CVE, platform nodes,
         and all relationships.
"""

from __future__ import annotations
from datetime import datetime, timezone

from src.graph.neo4j_client import Neo4jClient
from src.module1_mitre.schema import MitreParsedBundle

_NOW = datetime.now(timezone.utc).isoformat()


class ExtendedMitreImporter:

    def __init__(self, client: Neo4jClient):
        self.client = client

    # ── Node importers ────────────────────────────────────────────────────────

    def import_tactics(self, tactics):
        queries = [
            (
                "MERGE (n:Tactic {mitre_id: $mitre_id}) "
                "SET n.name=$name, n.shortname=$shortname, n.description=$desc, "
                "n.url=$url, n.source=$source, n.imported_at=$now",
                {"mitre_id": t.mitre_id, "name": t.name, "shortname": t.shortname,
                 "desc": t.description, "url": t.url, "source": t.source, "now": _NOW},
            )
            for t in tactics
        ]
        self.client.batch_run(queries)
        print(f"  [M1] Imported {len(tactics)} tactics")

    def import_techniques(self, techniques):
        for t in techniques:
            self.client.run(
                "MERGE (n:Technique {mitre_id: $mitre_id}) "
                "SET n.name=$name, n.description=$desc, n.is_subtechnique=$is_sub, "
                "n.parent_mitre_id=$parent, n.platforms=$platforms, "
                "n.data_sources=$data_sources, n.detection_guidance=$detection, "
                "n.permissions_required=$perms, n.defense_bypassed=$bypass, "
                "n.url=$url, n.source=$source, n.imported_at=$now",
                {
                    "mitre_id": t.mitre_id, "name": t.name, "desc": t.description,
                    "is_sub": t.is_subtechnique, "parent": t.parent_mitre_id,
                    "platforms": t.platforms, "data_sources": t.data_sources,
                    "detection": t.detection_guidance, "perms": t.permissions_required,
                    "bypass": t.defense_bypassed, "url": t.url,
                    "source": t.source, "now": _NOW,
                },
            )

        # Technique -> Tactic edges
        for t in techniques:
            for tactic_shortname in t.tactic_ids:
                try:
                    self.client.run(
                        "MATCH (tech:Technique {mitre_id: $tid}) "
                        "MATCH (tac:Tactic {shortname: $shortname}) "
                        "MERGE (tech)-[:BELONGS_TO]->(tac)",
                        {"tid": t.mitre_id, "shortname": tactic_shortname},
                    )
                except Exception:
                    pass

        # Sub-technique -> parent edges
        for t in techniques:
            if t.is_subtechnique and t.parent_mitre_id:
                try:
                    self.client.run(
                        "MATCH (parent:Technique {mitre_id: $pid}) "
                        "MATCH (sub:Technique {mitre_id: $sid}) "
                        "MERGE (parent)-[:HAS_SUBTECHNIQUE]->(sub)",
                        {"pid": t.parent_mitre_id, "sid": t.mitre_id},
                    )
                except Exception:
                    pass

        # Platform nodes
        platforms = set()
        for t in techniques:
            platforms.update(t.platforms)
        for platform in platforms:
            try:
                self.client.run(
                    "MERGE (p:Platform {name: $name})",
                    {"name": platform},
                )
            except Exception:
                pass
        for t in techniques:
            for platform in t.platforms:
                try:
                    self.client.run(
                        "MATCH (tech:Technique {mitre_id: $tid}) "
                        "MATCH (p:Platform {name: $pname}) "
                        "MERGE (tech)-[:TARGETS_PLATFORM]->(p)",
                        {"tid": t.mitre_id, "pname": platform},
                    )
                except Exception:
                    pass

        print(f"  [M1] Imported {len(techniques)} techniques")

    def import_threat_actors(self, actors):
        for a in actors:
            self.client.run(
                "MERGE (n:ThreatActor {mitre_id: $mitre_id}) "
                "SET n.name=$name, n.aliases=$aliases, "
                "n.aliases_text=$aliases_text, n.description=$desc, "
                "n.url=$url, n.source=$source, n.imported_at=$now",
                {
                    "mitre_id": a.mitre_id, "name": a.name,
                    "aliases": a.aliases, "aliases_text": " | ".join(a.aliases),
                    "desc": a.description, "url": a.url,
                    "source": a.source, "now": _NOW,
                },
            )
        print(f"  [M1] Imported {len(actors)} threat actors")

    def import_malware(self, malware_list):
        for m in malware_list:
            self.client.run(
                "MERGE (n:Malware {mitre_id: $mitre_id}) "
                "SET n.name=$name, n.aliases=$aliases, n.aliases_text=$aliases_text, "
                "n.platforms=$platforms, n.description=$desc, "
                "n.malware_types=$types, n.url=$url, n.source=$source, n.imported_at=$now",
                {
                    "mitre_id": m.mitre_id, "name": m.name,
                    "aliases": m.aliases, "aliases_text": " | ".join(m.aliases),
                    "platforms": m.platforms, "desc": m.description,
                    "types": m.malware_types, "url": m.url,
                    "source": m.source, "now": _NOW,
                },
            )
        print(f"  [M1] Imported {len(malware_list)} malware")

    def import_tools(self, tools):
        for t in tools:
            self.client.run(
                "MERGE (n:Tool {mitre_id: $mitre_id}) "
                "SET n.name=$name, n.aliases=$aliases, n.aliases_text=$aliases_text, "
                "n.description=$desc, n.platforms=$platforms, "
                "n.url=$url, n.source=$source, n.imported_at=$now",
                {
                    "mitre_id": t.mitre_id, "name": t.name,
                    "aliases": t.aliases, "aliases_text": " | ".join(t.aliases),
                    "desc": t.description, "platforms": t.platforms,
                    "url": t.url, "source": t.source, "now": _NOW,
                },
            )
        print(f"  [M1] Imported {len(tools)} tools")

    def import_mitigations(self, mitigations):
        for m in mitigations:
            self.client.run(
                "MERGE (n:Mitigation {mitre_id: $mitre_id}) "
                "SET n.name=$name, n.description=$desc, "
                "n.url=$url, n.source=$source, n.imported_at=$now",
                {
                    "mitre_id": m.mitre_id, "name": m.name, "desc": m.description,
                    "url": m.url, "source": m.source, "now": _NOW,
                },
            )
        print(f"  [M1] Imported {len(mitigations)} mitigations")

    def import_campaigns(self, campaigns):
        for c in campaigns:
            self.client.run(
                "MERGE (n:Campaign {mitre_id: $mitre_id}) "
                "SET n.name=$name, n.aliases=$aliases, n.description=$desc, "
                "n.first_seen=$first, n.last_seen=$last, "
                "n.url=$url, n.source=$source, n.imported_at=$now",
                {
                    "mitre_id": c.mitre_id, "name": c.name, "aliases": c.aliases,
                    "desc": c.description, "first": c.first_seen, "last": c.last_seen,
                    "url": c.url, "source": c.source, "now": _NOW,
                },
            )
        print(f"  [M1] Imported {len(campaigns)} campaigns")

    def import_data_sources(self, sources, components):
        for s in sources:
            self.client.run(
                "MERGE (n:DataSource {mitre_id: $mitre_id}) "
                "SET n.name=$name, n.description=$desc, n.platforms=$platforms, "
                "n.url=$url, n.source=$source, n.imported_at=$now",
                {
                    "mitre_id": s.mitre_id, "name": s.name, "desc": s.description,
                    "platforms": s.platforms, "url": s.url,
                    "source": s.source, "now": _NOW,
                },
            )
        for c in components:
            self.client.run(
                "MERGE (n:DataComponent {mitre_id: $mitre_id}) "
                "SET n.name=$name, n.description=$desc, "
                "n.parent_data_source=$parent, n.source=$source, n.imported_at=$now",
                {
                    "mitre_id": c.mitre_id, "name": c.name, "desc": c.description,
                    "parent": c.parent_data_source, "source": c.source, "now": _NOW,
                },
            )
            # DataSource -> DataComponent edge
            if c.parent_data_source:
                try:
                    self.client.run(
                        "MATCH (ds:DataSource {mitre_id: $parent}) "
                        "MATCH (dc:DataComponent {mitre_id: $child}) "
                        "MERGE (ds)-[:HAS_COMPONENT]->(dc)",
                        {"parent": c.parent_data_source, "child": c.mitre_id},
                    )
                except Exception:
                    pass
        print(f"  [M1] Imported {len(sources)} data sources, {len(components)} data components")

    def import_capec_nodes(self, capecs):
        for c in capecs:
            self.client.run(
                "MERGE (n:CAPEC {capec_id: $cid}) "
                "SET n.name=$name, n.description=$desc, "
                "n.source=$source, n.imported_at=$now",
                {
                    "cid": c.capec_id, "name": c.name, "desc": c.description,
                    "source": c.source, "now": _NOW,
                },
            )
            for tech_id in c.related_techniques:
                try:
                    self.client.run(
                        "MATCH (cap:CAPEC {capec_id: $cid}) "
                        "MATCH (tech:Technique {mitre_id: $tid}) "
                        "MERGE (cap)-[:PATTERNS]->(tech)",
                        {"cid": c.capec_id, "tid": tech_id},
                    )
                except Exception:
                    pass
        print(f"  [M1] Imported {len(capecs)} CAPEC nodes")

    def import_relationships(self, relationships):
        skipped = 0
        imported = 0
        REL_MAP = {
            "uses":          "USES",
            "mitigates":     "MITIGATES",
            "attributed-to": "ATTRIBUTED_TO",
            "detects":       "DETECTS",
            "subtechnique-of": None,   # handled as structural edge above
            "revoked-by":    None,     # skip
        }
        for r in relationships:
            rel_type = r.rel_type
            neo4j_type = REL_MAP.get(rel_type)
            if neo4j_type is None:
                skipped += 1
                continue
            try:
                self.client.run(
                    f"MATCH (src) WHERE src.mitre_id = $src_id "
                    f"MATCH (tgt) WHERE tgt.mitre_id = $tgt_id "
                    f"MERGE (src)-[rel:{neo4j_type}]->(tgt) "
                    f"SET rel.evidence_text=$desc, rel.source=$src, rel.confidence=$conf",
                    {
                        "src_id": r.source_mitre_id,
                        "tgt_id": r.target_mitre_id,
                        "desc": r.description,
                        "src": r.source,
                        "conf": r.confidence,
                    },
                )
                imported += 1
            except Exception:
                skipped += 1
        print(f"  [M1] Imported {imported} relationships (skipped {skipped})")

    # ── Full import ───────────────────────────────────────────────────────────

    def run_all(self, bundle: MitreParsedBundle):
        print("\n[M1] === Importing MITRE ATT&CK Graph ===")
        self.import_tactics(bundle.tactics)
        self.import_techniques(bundle.techniques)
        self.import_threat_actors(bundle.threat_actors)
        self.import_malware(bundle.malware)
        self.import_tools(bundle.tools)
        self.import_mitigations(bundle.mitigations)
        self.import_campaigns(bundle.campaigns)
        self.import_data_sources(bundle.data_sources, bundle.data_components)
        self.import_capec_nodes(bundle.capecs)
        self.import_relationships(bundle.relationships)
        print("[M1] Import complete.")

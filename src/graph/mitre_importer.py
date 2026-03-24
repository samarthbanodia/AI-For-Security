import json
import os
from datetime import datetime, timezone

from src.graph.neo4j_client import Neo4jClient

_NOW = datetime.now(timezone.utc).isoformat()


class MitreGraphImporter:

    def __init__(self, client: Neo4jClient):
        self.client = client

    def import_tactics(self, tactics: list[dict]):
        queries = []
        for t in tactics:
            q = (
                "MERGE (tac:Tactic {mitre_id: $mitre_id}) "
                "SET tac.name = $name, tac.shortname = $shortname, "
                "tac.description = $description, tac.source = $source, tac.imported_at = $imported_at",
                {
                    "mitre_id": t["mitre_id"],
                    "name": t["name"],
                    "shortname": t.get("shortname", ""),
                    "description": t.get("description", ""),
                    "source": t.get("source", "MITRE_STIX"),
                    "imported_at": _NOW,
                },
            )
            queries.append(q)
        self.client.batch_run(queries)
        print(f"  Imported {len(tactics)} tactics")

    def import_techniques(self, techniques: list[dict]):
        # Import technique nodes
        for t in techniques:
            self.client.run(
                "MERGE (tech:Technique {mitre_id: $mitre_id}) "
                "SET tech.name = $name, tech.description = $description, "
                "tech.is_subtechnique = $is_sub, tech.parent_mitre_id = $parent_id, "
                "tech.platforms = $platforms, tech.data_sources = $data_sources, "
                "tech.detection_guidance = $detection, tech.source = $source, "
                "tech.imported_at = $imported_at",
                {
                    "mitre_id": t["mitre_id"],
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "is_sub": t.get("is_subtechnique", False),
                    "parent_id": t.get("parent_mitre_id"),
                    "platforms": t.get("platforms", []),
                    "data_sources": t.get("data_sources", []),
                    "detection": t.get("detection_guidance", ""),
                    "source": t.get("source", "MITRE_STIX"),
                    "imported_at": _NOW,
                },
            )

        # Link techniques to tactics
        for t in techniques:
            for tactic_id in t.get("tactic_ids", []):
                self.client.run(
                    "MATCH (tech:Technique {mitre_id: $tech_id}) "
                    "MATCH (tac:Tactic {shortname: $tactic_shortname}) "
                    "MERGE (tech)-[:BELONGS_TO]->(tac)",
                    {"tech_id": t["mitre_id"], "tactic_shortname": tactic_id},
                )

        # Link sub-techniques to parents
        for t in techniques:
            if t.get("is_subtechnique") and t.get("parent_mitre_id"):
                self.client.run(
                    "MATCH (parent:Technique {mitre_id: $parent_id}) "
                    "MATCH (sub:Technique {mitre_id: $sub_id}) "
                    "MERGE (parent)-[:HAS_SUBTECHNIQUE]->(sub)",
                    {"parent_id": t["parent_mitre_id"], "sub_id": t["mitre_id"]},
                )

        print(f"  Imported {len(techniques)} techniques")

    def import_threat_actors(self, actors: list[dict]):
        for a in actors:
            aliases_text = " | ".join(a.get("aliases", []))
            self.client.run(
                "MERGE (ta:ThreatActor {name: $name}) "
                "SET ta.mitre_id = $mitre_id, ta.aliases = $aliases, "
                "ta.aliases_text = $aliases_text, ta.description = $description, "
                "ta.source = $source, ta.imported_at = $imported_at",
                {
                    "name": a["name"],
                    "mitre_id": a["mitre_id"],
                    "aliases": a.get("aliases", []),
                    "aliases_text": aliases_text,
                    "description": a.get("description", ""),
                    "source": a.get("source", "MITRE_STIX"),
                    "imported_at": _NOW,
                },
            )
        print(f"  Imported {len(actors)} threat actors")

    def import_malware(self, malware: list[dict]):
        for m in malware:
            self.client.run(
                "MERGE (mal:Malware {mitre_id: $mitre_id}) "
                "SET mal.name = $name, mal.aliases = $aliases, "
                "mal.platforms = $platforms, mal.description = $description, "
                "mal.source = $source, mal.imported_at = $imported_at",
                {
                    "mitre_id": m["mitre_id"],
                    "name": m["name"],
                    "aliases": m.get("aliases", []),
                    "platforms": m.get("platforms", []),
                    "description": m.get("description", ""),
                    "source": m.get("source", "MITRE_STIX"),
                    "imported_at": _NOW,
                },
            )
        print(f"  Imported {len(malware)} malware")

    def import_tools(self, tools: list[dict]):
        for t in tools:
            self.client.run(
                "MERGE (tool:Tool {mitre_id: $mitre_id}) "
                "SET tool.name = $name, tool.aliases = $aliases, "
                "tool.description = $description, tool.source = $source, "
                "tool.imported_at = $imported_at",
                {
                    "mitre_id": t["mitre_id"],
                    "name": t["name"],
                    "aliases": t.get("aliases", []),
                    "description": t.get("description", ""),
                    "source": t.get("source", "MITRE_STIX"),
                    "imported_at": _NOW,
                },
            )
        print(f"  Imported {len(tools)} tools")

    def import_mitigations(self, mitigations: list[dict]):
        for m in mitigations:
            self.client.run(
                "MERGE (mit:Mitigation {mitre_id: $mitre_id}) "
                "SET mit.name = $name, mit.description = $description, "
                "mit.source = $source, mit.imported_at = $imported_at",
                {
                    "mitre_id": m["mitre_id"],
                    "name": m["name"],
                    "description": m.get("description", ""),
                    "source": m.get("source", "MITRE_STIX"),
                    "imported_at": _NOW,
                },
            )
        print(f"  Imported {len(mitigations)} mitigations")

    def import_campaigns(self, campaigns: list[dict]):
        for c in campaigns:
            self.client.run(
                "MERGE (camp:Campaign {mitre_id: $mitre_id}) "
                "SET camp.name = $name, camp.aliases = $aliases, "
                "camp.description = $description, camp.source = $source, "
                "camp.imported_at = $imported_at",
                {
                    "mitre_id": c["mitre_id"],
                    "name": c["name"],
                    "aliases": c.get("aliases", []),
                    "description": c.get("description", ""),
                    "source": c.get("source", "MITRE_STIX"),
                    "imported_at": _NOW,
                },
            )
        print(f"  Imported {len(campaigns)} campaigns")

    def import_relationships(self, relationships: list[dict]):
        skipped = 0
        imported = 0
        for r in relationships:
            rel_type = r.get("rel_type", "")
            src_id = r.get("source_mitre_id", "")
            tgt_id = r.get("target_mitre_id", "")
            desc = r.get("description", "") or ""

            try:
                if rel_type == "uses":
                    self.client.run(
                        "MATCH (src) WHERE src.mitre_id = $src_id "
                        "MATCH (tgt) WHERE tgt.mitre_id = $tgt_id "
                        "MERGE (src)-[rel:USES]->(tgt) "
                        "SET rel.rel_type = $rel_type, rel.evidence_text = $desc, "
                        "rel.source = 'MITRE_STIX', rel.confidence = 0.97",
                        {"src_id": src_id, "tgt_id": tgt_id, "rel_type": rel_type, "desc": desc},
                    )
                elif rel_type == "mitigates":
                    self.client.run(
                        "MATCH (mit:Mitigation {mitre_id: $src_id}) "
                        "MATCH (tech:Technique {mitre_id: $tgt_id}) "
                        "MERGE (mit)-[rel:MITIGATES]->(tech) "
                        "SET rel.source = 'MITRE_STIX', rel.confidence = 0.97",
                        {"src_id": src_id, "tgt_id": tgt_id},
                    )
                elif rel_type == "attributed-to":
                    self.client.run(
                        "MATCH (camp:Campaign {mitre_id: $src_id}) "
                        "MATCH (actor:ThreatActor {mitre_id: $tgt_id}) "
                        "MERGE (camp)-[rel:ATTRIBUTED_TO]->(actor) "
                        "SET rel.source = 'MITRE_STIX', rel.confidence = 0.97",
                        {"src_id": src_id, "tgt_id": tgt_id},
                    )
                elif rel_type == "detects":
                    self.client.run(
                        "MATCH (src) WHERE src.mitre_id = $src_id "
                        "MATCH (tgt:Technique {mitre_id: $tgt_id}) "
                        "MERGE (src)-[rel:DETECTS]->(tgt) "
                        "SET rel.source = 'MITRE_STIX', rel.confidence = 0.97",
                        {"src_id": src_id, "tgt_id": tgt_id},
                    )
                imported += 1
            except Exception as e:
                skipped += 1

        print(f"  Imported {imported} relationships (skipped {skipped})")

    def run_all(self, processed_data_dir: str):
        print(f"\n=== MITRE Graph Import from {processed_data_dir} ===")

        file_map = {
            "tactics": "mitre_tactics.json",
            "techniques": "mitre_techniques.json",
            "threat_actors": "mitre_actors.json",
            "malware": "mitre_malware.json",
            "tools": "mitre_tools.json",
            "mitigations": "mitre_mitigations.json",
            "campaigns": "mitre_campaigns.json",
            "relationships": "mitre_relationships.json",
        }

        for key, filename in file_map.items():
            path = os.path.join(processed_data_dir, filename)
            if not os.path.exists(path):
                print(f"  Skipping {filename} (not found)")
                continue
            with open(path, encoding="utf-8") as f:
                data = json.load(f)

            getattr(self, f"import_{key}")(data)

        # Print stats
        stats = self.client.run(
            "MATCH (n) RETURN labels(n)[0] as label, count(*) as count ORDER BY count DESC"
        )
        print("\n=== Graph Stats ===")
        total_nodes = 0
        for row in stats:
            print(f"  {row['label']}: {row['count']}")
            total_nodes += row["count"]
        print(f"  TOTAL NODES: {total_nodes}")

        rel_count = self.client.run("MATCH ()-[r]->() RETURN count(r) as count")
        print(f"  TOTAL RELATIONSHIPS: {rel_count[0]['count']}")
        print("MITRE import complete.")

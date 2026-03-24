from datetime import datetime, timezone
from src.graph.neo4j_client import Neo4jClient

_NOW = datetime.now(timezone.utc).isoformat()


class ReportGraphImporter:

    def __init__(self, client: Neo4jClient):
        self.client = client

    def import_report(self, report_data: dict):
        doc_id = report_data["doc_id"]
        node_count = 0
        edge_count = 0

        # 1. Import ThreatActors from report
        for actor in report_data.get("threat_actors", []):
            name = actor["name"]
            self.client.run(
                "MERGE (ta:ThreatActor {name: $name}) "
                "SET ta.source = 'REPORT_NLP', ta.source_doc = $doc_id, "
                "ta.confidence = $confidence, ta.aliases = $aliases, "
                "ta.nation_state = $nation_state, ta.motivation = $motivation, "
                "ta.imported_at = $now",
                {
                    "name": name,
                    "doc_id": doc_id,
                    "confidence": actor.get("confidence", 0.7),
                    "aliases": actor.get("aliases", []),
                    "nation_state": actor.get("nation_state", ""),
                    "motivation": actor.get("motivation", "unknown"),
                    "now": _NOW,
                },
            )
            node_count += 1

            # Try to find SAME_AS match in MITRE by aliases
            for alias in [name] + actor.get("aliases", []):
                matches = self.client.run(
                    "MATCH (mitre_actor:ThreatActor) "
                    "WHERE mitre_actor.source = 'MITRE_STIX' AND "
                    "(mitre_actor.name = $alias OR $alias IN mitre_actor.aliases) "
                    "RETURN mitre_actor.name as mitre_name LIMIT 1",
                    {"alias": alias},
                )
                if matches:
                    self.client.run(
                        "MATCH (report_actor:ThreatActor {name: $report_name}) "
                        "MATCH (mitre_actor:ThreatActor {name: $mitre_name}) "
                        "MERGE (report_actor)-[r:SAME_AS]->(mitre_actor) "
                        "SET r.confidence = $conf, r.source = 'REPORT_NLP'",
                        {
                            "report_name": name,
                            "mitre_name": matches[0]["mitre_name"],
                            "conf": actor.get("confidence", 0.7),
                        },
                    )
                    edge_count += 1
                    break

        # 2. Import AttackTypes as Technique nodes + create edges
        for attack in report_data.get("attack_types", []):
            tech_id = attack.get("mitre_technique_id")
            if tech_id:
                # Link actors to this MITRE technique
                for actor in report_data.get("threat_actors", []):
                    self.client.run(
                        "MATCH (ta:ThreatActor {name: $actor_name}) "
                        "MATCH (tech:Technique {mitre_id: $tech_id}) "
                        "MERGE (ta)-[r:USED_TECHNIQUE]->(tech) "
                        "SET r.source_doc = $doc_id, r.confidence = $conf, "
                        "r.evidence_text = $desc, r.source = 'REPORT_NLP'",
                        {
                            "actor_name": actor["name"],
                            "tech_id": tech_id,
                            "doc_id": doc_id,
                            "conf": min(actor.get("confidence", 0.7), attack.get("confidence", 0.7)),
                            "desc": attack.get("description", ""),
                        },
                    )
                    edge_count += 1

        # 3. Import Targets
        for target in report_data.get("targets", []):
            self.client.run(
                "MERGE (tgt:Target {name: $name}) "
                "SET tgt.sector = $sector, tgt.country = $country, "
                "tgt.domain = $domain, tgt.criticality = $criticality, "
                "tgt.source = 'REPORT_NLP', tgt.source_doc = $doc_id, "
                "tgt.confidence = $conf, tgt.imported_at = $now",
                {
                    "name": target["name"],
                    "sector": target.get("sector", "unknown"),
                    "country": target.get("country", "India"),
                    "domain": target.get("domain", ""),
                    "criticality": target.get("criticality", "medium"),
                    "doc_id": doc_id,
                    "conf": target.get("confidence", 0.7),
                    "now": _NOW,
                },
            )
            node_count += 1

        # 4. Import Indicators
        for indicator in report_data.get("indicators", []):
            self.client.run(
                "MERGE (ind:Indicator {value: $value}) "
                "SET ind.type = $type, ind.context = $context, "
                "ind.confidence = $conf, ind.source_doc = $doc_id, "
                "ind.source = 'REPORT_NLP', ind.imported_at = $now",
                {
                    "value": indicator["value"],
                    "type": indicator.get("type", "unknown"),
                    "context": indicator.get("context", ""),
                    "conf": indicator.get("confidence", 0.7),
                    "doc_id": doc_id,
                    "now": _NOW,
                },
            )
            node_count += 1

        # 5. Import explicit Relationships
        for rel in report_data.get("relationships", []):
            src_name = rel.get("source_name", "")
            tgt_name = rel.get("target_name", "")
            rel_type = rel.get("relationship", "ASSOCIATED_WITH").replace(" ", "_").upper()

            # Find source node
            src_result = self.client.run(
                "MATCH (n) WHERE n.name = $name RETURN elementId(n) as id LIMIT 1",
                {"name": src_name},
            )
            tgt_result = self.client.run(
                "MATCH (n) WHERE n.name = $name OR n.mitre_id = $name RETURN elementId(n) as id LIMIT 1",
                {"name": tgt_name},
            )

            if src_result and tgt_result:
                try:
                    self.client.run(
                        f"MATCH (src) WHERE elementId(src) = $src_id "
                        f"MATCH (tgt) WHERE elementId(tgt) = $tgt_id "
                        f"MERGE (src)-[r:{rel_type}]->(tgt) "
                        f"SET r.source = 'REPORT_NLP', r.source_doc = $doc_id, "
                        f"r.confidence = $conf, r.evidence_text = $evidence",
                        {
                            "src_id": src_result[0]["id"],
                            "tgt_id": tgt_result[0]["id"],
                            "doc_id": doc_id,
                            "conf": rel.get("confidence", 0.7),
                            "evidence": rel.get("evidence_text", ""),
                        },
                    )
                    edge_count += 1
                except Exception as e:
                    pass  # Skip invalid relationship types

        print(f"Report {doc_id} imported: {node_count} nodes, {edge_count} edges")

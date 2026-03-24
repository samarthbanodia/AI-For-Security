import re
from src.graph.neo4j_client import Neo4jClient


class GraphRetriever:

    def __init__(self, neo4j_client: Neo4jClient):
        self.client = neo4j_client

    def extract_graph_entities(self, query: str) -> dict:
        technique_ids = re.findall(r"T\d{4}(?:\.\d{3})?", query)
        ip_addresses = re.findall(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", query)
        cve_ids = re.findall(r"CVE-\d{4}-\d+", query, re.IGNORECASE)

        # Check for known actor names (common ones)
        known_actors = [
            "APT36", "APT41", "Lazarus", "Equation", "Fancy Bear", "Cozy Bear",
            "Pakistan Cyber Force", "Team Insane PK", "Silent Cyber Force",
            "Transparent Tribe", "SideCopy", "Mythic Kitten",
        ]
        actor_names = [a for a in known_actors if a.lower() in query.lower()]

        return {
            "technique_ids": technique_ids,
            "ip_addresses": ip_addresses,
            "cve_ids": cve_ids,
            "actor_names": actor_names,
        }

    def retrieve(self, query: str, top_k: int = 30) -> list[dict]:
        entities = self.extract_graph_entities(query)
        results = []

        all_ids = entities["technique_ids"] + entities["cve_ids"]
        all_names = entities["actor_names"]

        # Template A: TTP Fingerprint (if technique IDs found)
        if entities["technique_ids"]:
            try:
                rows = self.client.run(
                    """
                    MATCH (ta:ThreatActor)-[:USES]->(t:Technique)
                    WHERE t.mitre_id IN $ids
                    WITH ta, collect(DISTINCT t) as techs, count(DISTINCT t) as overlap
                    MATCH (ta)-[:USES]->(all_t:Technique)
                    RETURN ta.name as actor_name, ta.mitre_id as actor_id,
                           overlap, collect(DISTINCT all_t.mitre_id) as all_ttps
                    ORDER BY overlap DESC LIMIT 10
                    """,
                    {"ids": entities["technique_ids"]},
                )
                for i, row in enumerate(rows):
                    results.append({
                        "id": f"graph_ttp_{row.get('actor_id', i)}",
                        "score": 1.0 / (i + 1),
                        "metadata": {
                            "node_type": "ThreatActor",
                            "name": row.get("actor_name", ""),
                            "mitre_id": row.get("actor_id", ""),
                            "source": "MITRE_STIX",
                            "text": f"Actor: {row.get('actor_name')} uses {row.get('overlap')} of queried techniques. All TTPs: {', '.join(row.get('all_ttps', [])[:10])}",
                            "text_preview": f"Actor: {row.get('actor_name')} uses {row.get('overlap')} of queried techniques.",
                        },
                        "channel": "graph",
                        "rank": len(results) + 1,
                    })
            except Exception as e:
                print(f"  Graph Template A error: {e}")

        # Template B: Actor Profile (if actor names found)
        if entities["actor_names"]:
            try:
                rows = self.client.run(
                    """
                    MATCH (ta:ThreatActor)
                    WHERE ta.name IN $names OR any(a IN ta.aliases WHERE a IN $names)
                    MATCH (ta)-[r:USES]->(t:Technique)
                    OPTIONAL MATCH (t)-[:BELONGS_TO]->(tac:Tactic)
                    RETURN ta.name as actor_name, t.mitre_id as tech_id, t.name as tech_name,
                           tac.name as tactic_name, r.evidence_text as evidence
                    LIMIT 20
                    """,
                    {"names": entities["actor_names"]},
                )
                for i, row in enumerate(rows):
                    results.append({
                        "id": f"graph_actor_{row.get('tech_id', i)}_{i}",
                        "score": 0.9 / (i + 1),
                        "metadata": {
                            "node_type": "ActorTechnique",
                            "name": f"{row.get('actor_name')} uses {row.get('tech_name')}",
                            "mitre_id": row.get("tech_id", ""),
                            "source": "MITRE_STIX",
                            "text": (
                                f"{row.get('actor_name')} uses [{row.get('tech_id')}] {row.get('tech_name')} "
                                f"({row.get('tactic_name')}). {row.get('evidence', '')[:200]}"
                            ),
                            "text_preview": f"{row.get('actor_name')} -> {row.get('tech_id')}: {row.get('tech_name')}",
                        },
                        "channel": "graph",
                        "rank": len(results) + 1,
                    })
            except Exception as e:
                print(f"  Graph Template B error: {e}")

        # Template C: Fulltext search (always run)
        try:
            safe_query = re.sub(r'[+\-&|!(){}\[\]^"~*?:\\/]', " ", query)[:200]
            rows = self.client.run(
                """
                CALL db.index.fulltext.queryNodes('technique_fulltext', $query_str)
                YIELD node, score
                MATCH (node)-[:BELONGS_TO]->(tac:Tactic)
                OPTIONAL MATCH (ta:ThreatActor)-[:USES]->(node)
                RETURN node.mitre_id as mitre_id, node.name as name,
                       tac.name as tactic, score, collect(DISTINCT ta.name) as actors
                LIMIT 15
                """,
                {"query_str": safe_query},
            )
            for i, row in enumerate(rows):
                results.append({
                    "id": f"graph_ft_{row.get('mitre_id', i)}",
                    "score": float(row.get("score", 0)) / 10.0,
                    "metadata": {
                        "node_type": "Technique",
                        "name": row.get("name", ""),
                        "mitre_id": row.get("mitre_id", ""),
                        "source": "MITRE_STIX",
                        "text": f"[{row.get('mitre_id')}] {row.get('name')} | Tactic: {row.get('tactic')} | Used by: {', '.join(row.get('actors', [])[:5])}",
                        "text_preview": f"[{row.get('mitre_id')}] {row.get('name')} | Tactic: {row.get('tactic')}",
                    },
                    "channel": "graph",
                    "rank": len(results) + 1,
                })
        except Exception as e:
            print(f"  Graph Template C error: {e}")

        # Template D: K-hop context
        if all_ids or all_names:
            try:
                rows = self.client.run(
                    """
                    MATCH (n)
                    WHERE n.mitre_id IN $all_ids OR n.name IN $all_names
                    MATCH (n)-[r*1..2]-(related)
                    RETURN DISTINCT labels(related)[0] as type,
                           related.name as name,
                           related.mitre_id as mitre_id,
                           type(r[0]) as edge_type
                    LIMIT 30
                    """,
                    {"all_ids": all_ids, "all_names": all_names},
                )
                for i, row in enumerate(rows):
                    results.append({
                        "id": f"graph_khop_{row.get('mitre_id', row.get('name', i))}_{i}",
                        "score": 0.5 / (i + 1),
                        "metadata": {
                            "node_type": row.get("type", "Unknown"),
                            "name": row.get("name", ""),
                            "mitre_id": row.get("mitre_id", ""),
                            "source": "MITRE_STIX",
                            "text": f"{row.get('type')}: {row.get('name')} [{row.get('mitre_id', '')}] (via {row.get('edge_type')})",
                            "text_preview": f"{row.get('type')}: {row.get('name')}",
                        },
                        "channel": "graph",
                        "rank": len(results) + 1,
                    })
            except Exception as e:
                print(f"  Graph Template D error: {e}")

        # Deduplicate by ID
        seen = set()
        deduped = []
        for r in results:
            if r["id"] not in seen:
                seen.add(r["id"])
                deduped.append(r)

        # Re-rank by score
        deduped.sort(key=lambda x: x["score"], reverse=True)
        for i, r in enumerate(deduped[:top_k]):
            r["rank"] = i + 1

        print(f"Graph retrieval: {len(deduped[:top_k])} results")
        return deduped[:top_k]

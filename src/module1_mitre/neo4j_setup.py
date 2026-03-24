"""
Module 1 - Neo4j Schema Setup
==============================
Creates all constraints, indexes, and fulltext indexes for the MITRE KG.
Must be run once before any import. Safe to re-run (uses IF NOT EXISTS).
"""

from src.graph.neo4j_client import Neo4jClient


# Uniqueness constraints (also create B-tree index)
CONSTRAINTS = [
    ("Tactic",         "mitre_id"),
    ("Technique",      "mitre_id"),
    ("ThreatActor",    "mitre_id"),
    ("Malware",        "mitre_id"),
    ("Tool",           "mitre_id"),
    ("Mitigation",     "mitre_id"),
    ("Campaign",       "mitre_id"),
    ("DataSource",     "mitre_id"),
    ("DataComponent",  "mitre_id"),
    ("CVE",            "cve_id"),
    ("CWE",            "cwe_id"),
    ("CAPEC",          "capec_id"),
    ("Platform",       "name"),
    # Report-sourced nodes (Module 2)
    ("IntrusionSet",   "name"),
    ("AttackCampaign", "name"),
    ("Target",         "name"),
    ("Indicator",      "value"),
]

# Fulltext indexes for semantic search
FULLTEXT_INDEXES = [
    (
        "technique_fulltext",
        ["Technique"],
        ["name", "description", "detection_guidance"],
    ),
    (
        "actor_fulltext",
        ["ThreatActor"],
        ["name", "description", "aliases_text"],
    ),
    (
        "malware_fulltext",
        ["Malware"],
        ["name", "description", "aliases_text"],
    ),
    (
        "campaign_fulltext",
        ["Campaign", "AttackCampaign"],
        ["name", "description"],
    ),
    (
        "cve_fulltext",
        ["CVE"],
        ["cve_id", "description"],
    ),
    (
        "global_entity_fulltext",
        ["Technique", "ThreatActor", "Malware", "Tool", "Mitigation",
         "Campaign", "Target", "Indicator", "CVE"],
        ["name", "description"],
    ),
]


def setup_schema(client: Neo4jClient):
    """Create all constraints and indexes. Safe to re-run."""
    print("[M1] Setting up Neo4j schema constraints and indexes...")

    # Uniqueness constraints
    for label, prop in CONSTRAINTS:
        try:
            client.run(
                f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
            )
            print(f"  Constraint: {label}.{prop}")
        except Exception as e:
            print(f"  Constraint {label}.{prop} skipped: {e}")

    # Fulltext indexes
    for idx_name, labels, props in FULLTEXT_INDEXES:
        label_str = "|".join(labels)
        prop_str = ", ".join([f"n.{p}" for p in props])
        try:
            # Drop existing first to allow re-creation
            client.run(f"DROP INDEX {idx_name} IF EXISTS")
            client.run(
                f"CREATE FULLTEXT INDEX {idx_name} IF NOT EXISTS "
                f"FOR (n:{label_str}) ON EACH [{prop_str}]"
            )
            print(f"  Fulltext index: {idx_name} on {label_str}({', '.join(props)})")
        except Exception as e:
            print(f"  Fulltext index {idx_name} skipped: {e}")

    print("[M1] Schema setup complete.")


def verify_schema(client: Neo4jClient) -> dict:
    """Return counts of all node types to verify import."""
    result = {}
    labels = [
        "Tactic", "Technique", "ThreatActor", "Malware", "Tool",
        "Mitigation", "Campaign", "DataSource", "DataComponent",
        "CVE", "CWE", "CAPEC", "Platform",
    ]
    for label in labels:
        try:
            rows = client.run(f"MATCH (n:{label}) RETURN count(n) as cnt")
            result[label] = rows[0]["cnt"] if rows else 0
        except Exception:
            result[label] = 0

    rel_rows = client.run("MATCH ()-[r]->() RETURN type(r) as t, count(r) as cnt ORDER BY cnt DESC")
    result["_relationships"] = {r["t"]: r["cnt"] for r in rel_rows}
    return result

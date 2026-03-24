"""
Module 4 - GraphRAG: Community Detector
=========================================
Exports the Neo4j graph to networkx and runs Louvain community detection.
Stores community IDs back as node properties in Neo4j.

Communities represent natural clusters in the knowledge graph:
  - Tactic-aligned technique clusters
  - APT group + malware + tool clusters
  - Campaign + target + indicator clusters
  - Cross-cutting vulnerability clusters

Each community gets a numeric ID and will be summarized by an LLM (see summarizer.py).
"""

from __future__ import annotations
import json
import os
from collections import defaultdict

try:
    import networkx as nx
    from networkx.algorithms.community import louvain_communities
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False
    print("[M4-GraphRAG] Warning: networkx not available. Install networkx>=3.0")

from src.graph.neo4j_client import Neo4jClient


# Node types to include in community detection
COMMUNITY_NODE_LABELS = [
    "Technique", "ThreatActor", "Malware", "Tool", "Mitigation",
    "Campaign", "AttackCampaign", "Target", "Vulnerability", "Indicator",
    "Tactic", "IntrusionSet",
]

# Edge types that define community structure
COMMUNITY_EDGE_TYPES = [
    "USES", "MITIGATES", "BELONGS_TO", "TARGETS", "CONDUCTED",
    "DEPLOYED", "MAPS_TO", "SAME_AS", "OBSERVED_USING", "ATTACK_CHAIN",
    "ATTRIBUTED_TO", "EXPLOITS_TECHNIQUE",
]


class CommunityDetector:

    def __init__(self, client: Neo4jClient):
        self.client = client
        self.communities: dict[str, int] = {}    # node_name -> community_id
        self.community_members: dict[int, list[str]] = defaultdict(list)

    # ── Graph export from Neo4j ───────────────────────────────────────────────

    def export_to_networkx(self) -> "nx.Graph | None":
        if not HAS_NETWORKX:
            return None

        G = nx.Graph()

        # Load nodes
        label_clause = "|".join(COMMUNITY_NODE_LABELS)
        rows = self.client.run(
            f"MATCH (n) WHERE any(l IN labels(n) WHERE l IN {json.dumps(COMMUNITY_NODE_LABELS)}) "
            f"RETURN elementId(n) as eid, labels(n)[0] as label, "
            f"coalesce(n.name, n.value, n.mitre_id) as name, "
            f"n.mitre_id as mitre_id"
        )
        eid_to_name: dict[str, str] = {}
        for row in rows:
            eid = row["eid"]
            name = row.get("name") or eid
            label = row.get("label", "Unknown")
            mitre_id = row.get("mitre_id", "")
            node_key = f"{label}::{name}"
            eid_to_name[eid] = node_key
            G.add_node(node_key, label=label, name=name, mitre_id=mitre_id)

        # Load edges
        edge_type_clause = json.dumps(COMMUNITY_EDGE_TYPES)
        rows = self.client.run(
            f"MATCH (a)-[r]->(b) "
            f"WHERE type(r) IN {edge_type_clause} "
            f"AND any(l IN labels(a) WHERE l IN {json.dumps(COMMUNITY_NODE_LABELS)}) "
            f"AND any(l IN labels(b) WHERE l IN {json.dumps(COMMUNITY_NODE_LABELS)}) "
            f"RETURN elementId(a) as a_eid, elementId(b) as b_eid, type(r) as rel_type "
            f"LIMIT 100000"
        )
        for row in rows:
            a_key = eid_to_name.get(row["a_eid"])
            b_key = eid_to_name.get(row["b_eid"])
            if a_key and b_key and a_key != b_key:
                G.add_edge(a_key, b_key, rel_type=row["rel_type"])

        print(f"[M4-GraphRAG] Exported graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        return G

    # ── Louvain community detection ───────────────────────────────────────────

    def detect_communities(self, resolution: float = 1.0) -> dict[int, list[str]]:
        if not HAS_NETWORKX:
            print("[M4-GraphRAG] networkx not available; skipping community detection")
            return {}

        G = self.export_to_networkx()
        if G is None or G.number_of_nodes() == 0:
            return {}

        # Louvain on largest connected component
        components = list(nx.connected_components(G))
        largest_cc = G.subgraph(max(components, key=len))
        print(f"[M4-GraphRAG] Running Louvain on {largest_cc.number_of_nodes()} nodes...")

        try:
            communities = louvain_communities(largest_cc, resolution=resolution, seed=42)
        except Exception as e:
            print(f"[M4-GraphRAG] Louvain failed: {e}")
            return {}

        self.community_members = defaultdict(list)
        for comm_id, members in enumerate(communities):
            for node in members:
                self.community_members[comm_id].append(node)
                self.communities[node] = comm_id

        print(f"[M4-GraphRAG] Found {len(communities)} communities")
        for cid, members in sorted(self.community_members.items())[:5]:
            print(f"  Community {cid}: {len(members)} nodes (sample: {members[:3]})")

        return dict(self.community_members)

    # ── Write community IDs back to Neo4j ────────────────────────────────────

    def write_community_ids_to_neo4j(self):
        """Store community_id as a property on each node."""
        count = 0
        for node_key, comm_id in self.communities.items():
            parts = node_key.split("::", 1)
            if len(parts) != 2:
                continue
            label, name = parts
            try:
                self.client.run(
                    f"MATCH (n:{label}) WHERE n.name = $name OR n.value = $name OR n.mitre_id = $name "
                    f"SET n.community_id = $cid",
                    {"name": name, "cid": comm_id},
                )
                count += 1
            except Exception:
                pass
        print(f"[M4-GraphRAG] Wrote community_id to {count} nodes")

    # ── Load communities from Neo4j ───────────────────────────────────────────

    def load_communities_from_neo4j(self) -> dict[int, list[dict]]:
        """
        Load nodes grouped by community_id from Neo4j.
        Returns {community_id: [node_info, ...]}
        """
        rows = self.client.run(
            "MATCH (n) WHERE n.community_id IS NOT NULL "
            "RETURN n.community_id as cid, labels(n)[0] as label, "
            "coalesce(n.name, n.value) as name, "
            "n.mitre_id as mitre_id, n.description as desc "
            "ORDER BY n.community_id"
        )
        communities: dict[int, list[dict]] = defaultdict(list)
        for row in rows:
            communities[row["cid"]].append({
                "label": row["label"],
                "name": row["name"],
                "mitre_id": row.get("mitre_id", ""),
                "description": (row.get("desc") or "")[:200],
            })
        return dict(communities)

    # ── Full pipeline ─────────────────────────────────────────────────────────

    def run(self, resolution: float = 1.0) -> dict[int, list[dict]]:
        print("\n[M4-GraphRAG] === Community Detection ===")
        self.detect_communities(resolution=resolution)
        if self.community_members:
            self.write_community_ids_to_neo4j()
        return self.load_communities_from_neo4j()

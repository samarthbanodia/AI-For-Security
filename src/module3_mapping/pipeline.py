"""
Module 3 - Graph Fusion Pipeline
===================================
Runs entity resolution, TTP alignment, and bridge building in sequence.

This module is the "glue" that makes the combined graph meaningful:
  - SAME_AS edges: report entities ↔ MITRE canonical nodes
  - MAPS_TO edges: attack descriptions/vulnerabilities → MITRE techniques
  - EXPLOITS_TECHNIQUE / OBSERVED_USING / ATTACK_CHAIN: derived traversal paths

After Module 3, any traversal query can cross from report observations
to MITRE ground truth and back.

Usage:
    from src.module3_mapping.pipeline import MappingPipeline
    pipeline = MappingPipeline()
    pipeline.run()
"""

from src.graph.neo4j_client import Neo4jClient
from src.module3_mapping.entity_resolver import EntityResolver
from src.module3_mapping.ttp_aligner import TTPAligner
from src.module3_mapping.bridge_builder import BridgeBuilder


class MappingPipeline:

    def __init__(self, use_embeddings: bool = True):
        self.neo4j = Neo4jClient()
        self.resolver = EntityResolver(self.neo4j, use_embeddings=use_embeddings)
        self.aligner = TTPAligner(self.neo4j)
        self.bridge = BridgeBuilder(self.neo4j)

    def run(self) -> dict:
        print("\n" + "="*60)
        print("MODULE 3: Graph Fusion & Mapping")
        print("="*60)

        results = {}

        # Step 1: Resolve entities to MITRE canonical nodes
        print("\n--- Step 1: Entity Resolution ---")
        results["entity_resolution"] = self.resolver.run_all()

        # Step 2: Align attack descriptions to MITRE techniques
        print("\n--- Step 2: TTP Alignment ---")
        results["ttp_alignment"] = self.aligner.run_all()

        # Step 3: Build cross-graph bridge edges
        print("\n--- Step 3: Bridge Building ---")
        results["bridge_edges"] = self.bridge.run_all()

        # Step 4: Print combined graph stats
        self._print_stats()

        return results

    def _print_stats(self):
        print("\n[M3] === Combined Graph Statistics ===")
        label_counts = self.neo4j.run(
            "MATCH (n) RETURN labels(n)[0] as label, count(n) as cnt ORDER BY cnt DESC"
        )
        total_nodes = 0
        for row in label_counts:
            print(f"  {row['label']}: {row['cnt']}")
            total_nodes += row["cnt"]
        print(f"  TOTAL NODES: {total_nodes}")

        rel_counts = self.neo4j.run(
            "MATCH ()-[r]->() RETURN type(r) as t, count(r) as cnt ORDER BY cnt DESC"
        )
        total_rels = 0
        for row in rel_counts:
            print(f"  [{row['t']}]: {row['cnt']}")
            total_rels += row["cnt"]
        print(f"  TOTAL RELATIONSHIPS: {total_rels}")

    def close(self):
        self.neo4j.close()

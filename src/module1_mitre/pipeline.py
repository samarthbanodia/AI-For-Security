"""
Module 1 - MITRE ATT&CK Graph Pipeline
========================================
Entry point: parse STIX → setup Neo4j schema → import all nodes/edges.

Usage:
    from src.module1_mitre.pipeline import MitreGraphPipeline
    pipeline = MitreGraphPipeline()
    pipeline.run()
"""

from src.config import settings
from src.graph.neo4j_client import Neo4jClient
from src.module1_mitre.extended_parser import ExtendedMitreParser
from src.module1_mitre.neo4j_setup import setup_schema, verify_schema
from src.module1_mitre.importer import ExtendedMitreImporter


class MitreGraphPipeline:

    def __init__(self):
        self.neo4j = Neo4jClient()
        self.parser = ExtendedMitreParser(settings.mitre_stix_path)
        self.importer = ExtendedMitreImporter(self.neo4j)

    def run(self) -> dict:
        print("\n" + "="*60)
        print("MODULE 1: MITRE ATT&CK Knowledge Graph")
        print("="*60)

        # Step 1: Setup schema
        setup_schema(self.neo4j)

        # Step 2: Parse STIX bundle
        bundle = self.parser.parse_all()

        # Step 3: Import to Neo4j
        self.importer.run_all(bundle)

        # Step 4: Verify
        stats = verify_schema(self.neo4j)
        print("\n[M1] Graph statistics:")
        for label, count in stats.items():
            if not label.startswith("_"):
                print(f"  {label}: {count}")
        if "_relationships" in stats:
            print("\n[M1] Relationship counts:")
            for rel_type, count in sorted(
                stats["_relationships"].items(), key=lambda x: -x[1]
            )[:15]:
                print(f"  {rel_type}: {count}")

        return stats

    def close(self):
        self.neo4j.close()

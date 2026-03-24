"""
Run with: python -m src.graph.run_graph_import
Imports MITRE ATT&CK + all processed threat reports into Neo4j.
"""
import glob
import json
import sys

from src.graph.neo4j_client import Neo4jClient
from src.graph.mitre_importer import MitreGraphImporter
from src.graph.report_importer import ReportGraphImporter


def main():
    print("=== Neo4j Knowledge Graph Import ===\n")

    client = Neo4jClient()
    client.setup_schema()

    # Import MITRE
    mitre_importer = MitreGraphImporter(client)
    mitre_importer.run_all("./data/processed")

    # Import all processed reports
    report_files = glob.glob("data/processed/report_*.json")
    if report_files:
        report_importer = ReportGraphImporter(client)
        for report_path in report_files:
            print(f"\nImporting report: {report_path}")
            with open(report_path, encoding="utf-8") as f:
                report_data = json.load(f)
            report_importer.import_report(report_data)
    else:
        print("\nNo report_*.json files found in data/processed/")
        print("Run 'python -m src.ingest.run_report <filepath>' to ingest threat reports.")

    # Final graph stats
    print("\n=== Final Graph Statistics ===")
    stats = client.run(
        "MATCH (n) RETURN labels(n)[0] as label, count(*) as count ORDER BY count DESC"
    )
    total_nodes = 0
    for row in stats:
        if row["label"]:
            print(f"  {row['label']:<20} {row['count']:>6}")
            total_nodes += row["count"]
    print(f"  {'TOTAL NODES':<20} {total_nodes:>6}")

    rel_stats = client.run(
        "MATCH ()-[r]->() RETURN type(r) as rel_type, count(*) as count ORDER BY count DESC"
    )
    print("\n  Relationships:")
    total_rels = 0
    for row in rel_stats:
        print(f"  {row['rel_type']:<25} {row['count']:>6}")
        total_rels += row["count"]
    print(f"  {'TOTAL RELATIONSHIPS':<25} {total_rels:>6}")

    client.close()
    print("\nImport complete.")


if __name__ == "__main__":
    main()

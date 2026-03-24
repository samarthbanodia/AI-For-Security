"""
Run with: python -m src.ingest.run_report <filepath>
Full NLP pipeline: load → chunk → extract → map TTPs → aggregate → save
"""
import json
import os
import sys

from src.config import settings
from src.ingest.doc_loader import DocumentLoader
from src.ingest.chunker import SentenceChunker
from src.ingest.gpt_extractor import GPT4oExtractor
from src.ingest.report_aggregator import ReportAggregator


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m src.ingest.run_report <filepath>")
        sys.exit(1)

    filepath = sys.argv[1]
    if not os.path.exists(filepath):
        print(f"ERROR: File not found: {filepath}")
        sys.exit(1)

    # Step 1: Load document
    print(f"\n[1/6] Loading document: {filepath}")
    loader = DocumentLoader()
    doc_data = loader.load(filepath)

    # Step 2: Chunk text
    print(f"\n[2/6] Chunking text...")
    chunker = SentenceChunker(
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )
    chunks = chunker.chunk(doc_data)

    # Save chunks for later use in Pinecone indexing
    os.makedirs("data/processed", exist_ok=True)
    chunks_path = f"data/processed/chunks_{doc_data['doc_id']}.json"
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"  Chunks saved to {chunks_path}")

    # Step 3: Extract entities from each chunk
    print(f"\n[3/6] Extracting entities with GPT-4o ({len(chunks)} chunks)...")
    extractor = GPT4oExtractor()
    chunk_results = extractor.process_document(chunks)

    # Step 4: Map TTPs to MITRE IDs
    mitre_path = "data/processed/mitre_techniques.json"
    if os.path.exists(mitre_path):
        print(f"\n[4/6] Mapping attack types to MITRE TTPs...")
        from src.ingest.ttp_mapper import TTPMapper
        mapper = TTPMapper.from_processed_dir("data/processed")
        chunk_results = mapper.enrich_extraction_results(chunk_results)
    else:
        print(f"\n[4/6] Skipping TTP mapping (mitre_techniques.json not found — run export_mitre first)")

    # Step 5: Aggregate across chunks
    print(f"\n[5/6] Aggregating results across {len(chunk_results)} chunks...")
    aggregator = ReportAggregator()
    aggregated = aggregator.aggregate(chunk_results, doc_data["doc_id"])

    # Step 6: Summary
    total_attacks = len(aggregated["attack_types"])
    mapped_attacks = sum(
        1 for a in aggregated["attack_types"] if a.get("mitre_technique_id")
    )

    print(f"\n[6/6] === EXTRACTION COMPLETE ===")
    print(f"  Threat Actors:         {len(aggregated['threat_actors'])}")
    print(f"  MITRE Techniques mapped: {mapped_attacks} / {total_attacks}")
    print(f"  Targets:               {len(aggregated['targets'])}")
    print(f"  Indicators:            {len(aggregated['indicators'])}")
    print(f"  Relationships:         {len(aggregated['relationships'])}")
    print(f"\n  Output: data/processed/report_{doc_data['doc_id']}.json")


if __name__ == "__main__":
    main()

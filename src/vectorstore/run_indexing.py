"""
Run with: python -m src.vectorstore.run_indexing
Indexes MITRE entities and all processed report chunks into Pinecone.
"""
import glob
import json
import os

from src.vectorstore.pinecone_client import PineconeClient
from src.vectorstore.encoder import OpenAIBM25Encoder
from src.vectorstore.indexer import PineconeIndexer
from src.ingest.mitre_models import MitreTechnique, MitreThreatActor, MitreMalware, MitreTool, MitreMitigation
from src.ingest.mitre_text_builder import MitreTextBuilder


def collect_mitre_texts(processed_dir: str) -> list[str]:
    texts = []
    loaders = [
        ("mitre_techniques.json", MitreTechnique, MitreTextBuilder.technique_to_text),
        ("mitre_actors.json", MitreThreatActor, MitreTextBuilder.actor_to_text),
        ("mitre_malware.json", MitreMalware, MitreTextBuilder.malware_to_text),
        ("mitre_tools.json", MitreTool, MitreTextBuilder.tool_to_text),
        ("mitre_mitigations.json", MitreMitigation, MitreTextBuilder.mitigation_to_text),
    ]
    for filename, model_cls, text_fn in loaders:
        path = os.path.join(processed_dir, filename)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for d in data:
                texts.append(text_fn(model_cls(**d)))
    return texts


def main():
    print("=== Pinecone Indexing Pipeline ===\n")

    # 1. Initialize Pinecone
    client = PineconeClient()
    client.create_index_if_not_exists()

    # 2. Initialize encoder
    encoder = OpenAIBM25Encoder()

    # 3. Collect all texts and fit BM25
    print("\nCollecting corpus for BM25 fitting...")
    all_texts = collect_mitre_texts("./data/processed")

    chunk_files = glob.glob("data/processed/chunks_*.json")
    for chunk_file in chunk_files:
        with open(chunk_file, encoding="utf-8") as f:
            chunks = json.load(f)
        all_texts.extend([c["text"] for c in chunks])

    print(f"Fitting BM25 on {len(all_texts)} documents...")
    encoder.fit_bm25(all_texts)

    # 4. Initialize indexer
    indexer = PineconeIndexer(client, encoder)

    # 5. Index MITRE data
    indexer.index_mitre_data("./data/processed")

    # 6. Index all report chunks
    for chunk_file in chunk_files:
        doc_id = chunk_file.replace("data/processed/chunks_", "").replace(".json", "")
        report_path = f"data/processed/report_{doc_id}.json"
        with open(chunk_file, encoding="utf-8") as f:
            chunks = json.load(f)
        indexer.index_report_chunks(report_path, chunks)

    # 7. Print index stats
    if client.index:
        stats = client.index.describe_index_stats()
        print(f"\n=== Pinecone Index Stats ===")
        print(f"  Total vector count: {stats.total_vector_count}")
        print(f"  Index name: {client.index_name}")

    print("\nIndexing complete.")


if __name__ == "__main__":
    main()

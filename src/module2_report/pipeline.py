"""
Module 2 - Threat Report Graph Pipeline
=========================================
Full pipeline: load documents → chunk → extract CTI entities+rels → aggregate → import to Neo4j.

Usage:
    from src.module2_report.pipeline import ReportGraphPipeline
    pipeline = ReportGraphPipeline()
    pipeline.run(["path/to/report.pdf", "path/to/report2.txt"])
"""

import json
import os
from pathlib import Path

from src.config import settings
from src.graph.neo4j_client import Neo4jClient
from src.ingest.doc_loader import DocumentLoader
from src.ingest.chunker import SentenceChunker
from src.module2_report.cti_extractor import CTIExtractor
from src.module2_report.graph_builder import CTIGraphBuilder
from src.module2_report.neo4j_importer import CTIGraphImporter
from src.module2_report.cti_models import CTIDocumentGraph


class ReportGraphPipeline:

    def __init__(self):
        self.neo4j = Neo4jClient()
        self.loader = DocumentLoader()
        self.chunker = SentenceChunker(
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
        self.extractor = CTIExtractor()
        self.builder = CTIGraphBuilder()
        self.importer = CTIGraphImporter(self.neo4j)

    def process_file(self, file_path: str) -> CTIDocumentGraph:
        """Process a single threat report file."""
        path = Path(file_path)
        print(f"\n[M2] Processing: {path.name}")

        # Load document — returns dict with doc_id, raw_text, filename
        doc_data = self.loader.load(file_path)
        if not doc_data or not doc_data.get("raw_text"):
            print(f"  Warning: could not load {file_path}")
            return None

        doc_id = doc_data["doc_id"]

        # Chunk — SentenceChunker takes the full doc dict
        chunks = self.chunker.chunk(doc_data)
        print(f"  [M2] {len(chunks)} chunks from {path.name}")

        # Extract entities + relationships per chunk
        chunk_results = self.extractor.process_document(chunks)

        # Aggregate into document-level graph
        graph = self.builder.build(
            doc_id=doc_id,
            doc_title=doc_id.replace("_", " ").title(),
            source_file=file_path,
            chunk_results=chunk_results,
        )

        return graph

    def run(
        self,
        file_paths: list[str],
        save_graphs_dir: str = "data/processed/cti_graphs",
        import_to_neo4j: bool = True,
    ) -> list[CTIDocumentGraph]:
        """Process multiple report files."""
        print("\n" + "="*60)
        print("MODULE 2: Threat Report Graph Pipeline")
        print("="*60)

        os.makedirs(save_graphs_dir, exist_ok=True)
        graphs = []

        for file_path in file_paths:
            if not os.path.exists(file_path):
                print(f"  Warning: {file_path} not found, skipping")
                continue

            graph = self.process_file(file_path)
            if graph is None:
                continue

            graphs.append(graph)

            # Save graph to JSON
            out_path = os.path.join(save_graphs_dir, f"{graph.doc_id}.json")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(graph.model_dump_json(indent=2))
            print(f"  [M2] Saved graph to {out_path}")

            # Import to Neo4j
            if import_to_neo4j:
                self.importer.import_document(graph)

        print(f"\n[M2] Processed {len(graphs)} documents")
        return graphs

    def run_from_reports_dir(
        self,
        reports_dir: str = "data/reports",
        extensions: list[str] = (".pdf", ".txt", ".md"),
        import_to_neo4j: bool = True,
    ) -> list[CTIDocumentGraph]:
        """Auto-discover and process all reports in a directory."""
        files = []
        for ext in extensions:
            files.extend(Path(reports_dir).glob(f"**/*{ext}"))
        file_paths = [str(f) for f in files]
        print(f"[M2] Found {len(file_paths)} report files in {reports_dir}")
        return self.run(file_paths, import_to_neo4j=import_to_neo4j)

    def close(self):
        self.neo4j.close()

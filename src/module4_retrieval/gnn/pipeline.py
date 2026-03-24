"""
Module 4 - GNN Pipeline
=========================
Full GNN pipeline: load graph → train → retrieve → generate answers.

This is a standalone retrieval pipeline (separate from GraphRAG).
Can be compared against GraphRAG via Module 5 evaluation.

Usage:
    from src.module4_retrieval.gnn.pipeline import GNNPipeline
    pipeline = GNNPipeline()
    pipeline.train()              # Train the GNN
    result = pipeline.query("What techniques does APT36 use?")
"""

import time

from src.config import settings
from src.graph.neo4j_client import Neo4jClient
from src.generation.context_assembler import ContextAssembler
from src.generation.answer_generator import AnswerGenerator
from src.confidence.scorer import ConfidenceScorer
from src.audit.logger import AuditLogger
from src.module4_retrieval.gnn.graph_loader import GNNGraphLoader
from src.module4_retrieval.gnn.trainer import GNNTrainer
from src.module4_retrieval.gnn.retriever import GNNRetriever


class GNNPipeline:
    """
    Production GNN-based retrieval + answer generation pipeline.
    Complements GraphRAG by using learned structural embeddings.
    """

    def __init__(self):
        print("[M4-GNN] Initializing GNN Pipeline...")
        self.neo4j = Neo4jClient()
        self.loader = GNNGraphLoader(self.neo4j)
        self.trainer = GNNTrainer(epochs=30, lr=1e-3, batch_size=1024)
        self.retriever = GNNRetriever()
        self.context_assembler = ContextAssembler()
        self.answer_generator = AnswerGenerator()
        self.confidence_scorer = ConfidenceScorer()
        self.audit_logger = AuditLogger()
        self._graph_data = None
        print("[M4-GNN] Pipeline ready.")

    def train(self, force_retrain: bool = False):
        """Load graph and train GNN. Skip if embeddings already exist."""
        import os
        from src.module4_retrieval.gnn.trainer import EMBEDS_PATH

        if not force_retrain and os.path.exists(EMBEDS_PATH):
            print(f"[M4-GNN] GNN embeddings already exist at {EMBEDS_PATH}. Skipping training.")
            print("[M4-GNN] Use train(force_retrain=True) to retrain.")
            return

        print("\n[M4-GNN] === Training GNN ===")

        # Load graph from Neo4j
        self._graph_data = self.loader.load_graph()
        if not self._graph_data or self._graph_data.get("num_nodes", 0) == 0:
            print("[M4-GNN] No graph data available. Run Module 1-3 first.")
            return

        # Train
        embeddings, attentions = self.trainer.train(self._graph_data)

        # Reload retriever with fresh embeddings
        self.retriever._try_load()
        self.retriever.load_attention_weights(attentions)

        print(f"[M4-GNN] Training complete. Embeddings shape: {embeddings.shape}")

    def query(self, analyst_question: str, top_k: int = 20) -> dict:
        """
        GNN-based retrieval + answer generation.
        """
        start_time = time.time()

        try:
            # Step 1: GNN retrieval
            print(f"\n[1/3] GNN retrieval for: {analyst_question[:60]}...")
            gnn_results = self.retriever.retrieve(analyst_question, top_k=top_k)

            if not gnn_results:
                return {
                    "query": analyst_question,
                    "error": "No GNN results (run training first)",
                    "answer": {},
                    "confidence": {"overall": 0.0, "label": "VERY LOW"},
                }

            # Step 2: Context assembly
            print(f"\n[2/3] Assembling context from {len(gnn_results)} GNN nodes...")
            context = self.context_assembler.assemble(gnn_results, analyst_question)

            # Step 3: Answer generation
            print(f"\n[3/3] Generating answer...")
            answer = self.answer_generator.generate(analyst_question, context)
            confidence = self.confidence_scorer.score_all(answer, gnn_results)

            latency_ms = int((time.time() - start_time) * 1000)
            result = {
                "query": analyst_question,
                "answer": answer,
                "confidence": confidence,
                "retrieval_metadata": {
                    "gnn_count": len(gnn_results),
                    "top_scores": [r["score"] for r in gnn_results[:5]],
                },
                "latency_ms": latency_ms,
                "pipeline_version": "gnn_v1",
            }

            run_id = self.audit_logger.log_pipeline_run(analyst_question, result)
            result["run_id"] = run_id

            print(f"\n[M4-GNN] Done in {latency_ms}ms | Confidence: {confidence['overall']}")
            return result

        except Exception as e:
            latency_ms = int((time.time() - start_time) * 1000)
            raise RuntimeError(f"GNN query failed: {e}") from e

    def close(self):
        self.neo4j.close()

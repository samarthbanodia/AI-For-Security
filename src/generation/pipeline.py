import time

from src.graph.neo4j_client import Neo4jClient
from src.vectorstore.pinecone_client import PineconeClient
from src.vectorstore.encoder import OpenAIBM25Encoder
from src.retrieval.sparse_retriever import SparseRetriever
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.rrf_fusion import RRFusion
from src.retrieval.query_router import QueryRouter
from src.retrieval.hyde import HyDEGenerator
from src.retrieval.retrieval_engine import RetrievalEngine
from src.reranker.colbert_reranker import ColBERTReranker
from src.generation.context_assembler import ContextAssembler
from src.generation.answer_generator import AnswerGenerator
from src.confidence.scorer import ConfidenceScorer
from src.audit.logger import AuditLogger
from src.config import settings


class GraphRAGPipeline:

    def __init__(self):
        print("Initializing GraphRAG Pipeline...")

        # Graph
        self.neo4j = Neo4jClient()

        # Vector store
        self.pinecone = PineconeClient()
        self.pinecone.create_index_if_not_exists()

        # Encoder
        self.encoder = OpenAIBM25Encoder()

        # Retrieval components
        self.router = QueryRouter()
        self.hyde = HyDEGenerator()
        self.sparse = SparseRetriever(self.pinecone, self.encoder)
        self.dense = DenseRetriever(self.pinecone, self.encoder, self.hyde)
        self.graph_retriever = GraphRetriever(self.neo4j)
        self.fusion = RRFusion()
        self.retrieval_engine = RetrievalEngine(
            self.sparse, self.dense, self.graph_retriever, self.fusion, self.router
        )

        # Reranker
        self.reranker = ColBERTReranker()

        # Generation & scoring
        self.context_assembler = ContextAssembler()
        self.answer_generator = AnswerGenerator()
        self.confidence_scorer = ConfidenceScorer()

        # Audit
        self.audit_logger = AuditLogger()

        print("Pipeline ready.")

    def query(self, analyst_question: str) -> dict:
        start_time = time.time()

        try:
            # Step 1: Retrieval
            print(f"\n[1/5] Retrieving candidates for: {analyst_question[:80]}...")
            retrieval_result = self.retrieval_engine.retrieve(
                analyst_question, top_k=settings.retrieval_top_k
            )

            # Step 2: Reranking
            print(f"\n[2/5] Reranking {len(retrieval_result['candidates'])} candidates...")
            rerank_result = self.reranker.rerank(
                analyst_question,
                retrieval_result["candidates"],
                top_k=settings.rerank_top_k,
                min_score=settings.confidence_threshold,
            )

            # Step 3: Context Assembly
            print(f"\n[3/5] Assembling context from {rerank_result['top_k']} reranked results...")
            context = self.context_assembler.assemble(
                rerank_result["reranked"], analyst_question
            )

            # Step 4: Answer Generation
            print(f"\n[4/5] Generating answer with GPT-4o...")
            answer = self.answer_generator.generate(analyst_question, context)

            # Step 5: Confidence Scoring
            print(f"\n[5/5] Computing confidence scores...")
            confidence = self.confidence_scorer.score_all(answer, rerank_result["reranked"])

            latency_ms = int((time.time() - start_time) * 1000)

            full_result = {
                "query": analyst_question,
                "answer": answer,
                "confidence": confidence,
                "retrieval_metadata": retrieval_result["metadata"],
                "reranking_metadata": {
                    "top_k": rerank_result["top_k"],
                    "dropped": rerank_result["dropped_count"],
                },
                "latency_ms": latency_ms,
                "pipeline_version": "1.0.0",
            }

            # Audit log
            run_id = self.audit_logger.log_pipeline_run(analyst_question, full_result)
            full_result["run_id"] = run_id

            print(f"\nQuery complete in {latency_ms}ms | Confidence: {confidence['overall']} ({confidence['label']})")
            return full_result

        except Exception as e:
            latency_ms = int((time.time() - start_time) * 1000)
            error_result = {
                "query": analyst_question,
                "error": str(e),
                "latency_ms": latency_ms,
                "pipeline_version": "1.0.0",
                "answer": {},
                "confidence": {"overall": 0.0, "label": "VERY LOW", "per_claim": []},
                "retrieval_metadata": {},
                "reranking_metadata": {"top_k": 0, "dropped": 0},
            }
            try:
                self.audit_logger.log_pipeline_run(analyst_question, error_result)
            except Exception:
                pass
            raise

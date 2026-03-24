"""
Module 4 - GraphRAG Pipeline
================================
Full GraphRAG pipeline: community detection → summarization → hybrid retrieval → generation.

Builds on top of the existing retrieval stack (sparse BM25 + dense BGE + graph Neo4j)
by adding community-based global context and local k-hop subgraph retrieval.

Usage:
    from src.module4_retrieval.graphrag.pipeline import GraphRAGPipelineV2
    pipeline = GraphRAGPipelineV2()
    pipeline.setup()              # Run once: detect communities + summarize
    result = pipeline.query("What techniques does APT36 use?")
"""

import time
import json

from src.config import settings
from src.graph.neo4j_client import Neo4jClient
from src.vectorstore.pinecone_client import PineconeClient
from src.vectorstore.encoder import OpenAIBM25Encoder
from src.retrieval.sparse_retriever import SparseRetriever
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.rrf_fusion import RRFusion
from src.retrieval.query_router import QueryRouter
from src.retrieval.hyde import HyDEGenerator
from src.reranker.colbert_reranker import ColBERTReranker
from src.generation.context_assembler import ContextAssembler
from src.generation.answer_generator import AnswerGenerator
from src.confidence.scorer import ConfidenceScorer
from src.audit.logger import AuditLogger
from src.module4_retrieval.graphrag.community_detector import CommunityDetector
from src.module4_retrieval.graphrag.community_summarizer import CommunitySummarizer
from src.module4_retrieval.graphrag.graphrag_retriever import GraphRAGRetriever


class GraphRAGPipelineV2:
    """
    Production GraphRAG pipeline integrating:
      - Community detection (Louvain)
      - Community summaries (LLM)
      - Local k-hop + global community retrieval
      - Dense (BGE-M3) + Sparse (BM25) retrieval
      - RRF fusion + ColBERT reranking
      - GPT-4o answer generation with confidence scoring
    """

    def __init__(self):
        print("[M4-GraphRAG] Initializing GraphRAG Pipeline V2...")
        self.neo4j = Neo4jClient()
        self.pinecone = PineconeClient()
        self.pinecone.create_index_if_not_exists()
        self.encoder = OpenAIBM25Encoder()
        self.router = QueryRouter()
        self.hyde = HyDEGenerator()
        self.sparse = SparseRetriever(self.pinecone, self.encoder)
        self.dense = DenseRetriever(self.pinecone, self.encoder, self.hyde)
        self.fusion = RRFusion()
        self.reranker = ColBERTReranker()
        self.context_assembler = ContextAssembler()
        self.answer_generator = AnswerGenerator()
        self.confidence_scorer = ConfidenceScorer()
        self.audit_logger = AuditLogger()

        # GraphRAG-specific components
        self.community_detector = CommunityDetector(self.neo4j)
        self.community_summarizer = CommunitySummarizer(self.neo4j)
        self.graphrag_retriever = GraphRAGRetriever(
            self.neo4j, self.community_summarizer
        )

        print("[M4-GraphRAG] Pipeline ready.")

    def setup(
        self,
        run_community_detection: bool = True,
        run_summarization: bool = True,
        community_resolution: float = 1.0,
    ):
        """
        One-time setup: detect communities and generate summaries.
        Skip if communities already exist in Neo4j.
        """
        print("\n[M4-GraphRAG] === Setup: Communities & Summaries ===")

        existing = self.neo4j.run("MATCH (cr:CommunityReport) RETURN count(cr) as cnt")
        existing_count = existing[0]["cnt"] if existing else 0
        if existing_count > 0:
            print(f"  Communities already exist ({existing_count} reports). Skipping setup.")
            self.graphrag_retriever._load_index()
            return

        if run_community_detection:
            communities = self.community_detector.run(resolution=community_resolution)
        else:
            communities = self.community_detector.load_communities_from_neo4j()

        if run_summarization and communities:
            self.community_summarizer.summarize_all(communities)
            # Reload index in retriever
            self.graphrag_retriever._load_index()

    def query(
        self,
        analyst_question: str,
        retrieval_mode: str = "hybrid",
        top_k: int = 80,
    ) -> dict:
        """
        Full GraphRAG query pipeline.
        retrieval_mode: 'local' | 'global' | 'hybrid'
        """
        start_time = time.time()

        try:
            # Step 1: GraphRAG retrieval (local + global)
            print(f"\n[1/5] GraphRAG retrieval ({retrieval_mode} mode)...")
            graphrag_results = self.graphrag_retriever.retrieve(
                analyst_question, mode=retrieval_mode, top_k=top_k // 2
            )

            # Step 2: Dense + Sparse retrieval
            print(f"\n[2/5] Dense + Sparse retrieval...")
            route = self.router.classify(analyst_question)
            dense_results = self.dense.retrieve(
                analyst_question, top_k=top_k // 2, use_hyde=route.get("use_hyde", False)
            )
            sparse_results = self.sparse.retrieve(analyst_question)

            # Step 3: RRF Fusion
            print(f"\n[3/5] Fusing {len(graphrag_results)} GraphRAG + {len(dense_results)} dense + {len(sparse_results)} sparse...")
            fused = self.fusion.fuse(sparse_results, dense_results, graphrag_results, {
                "sparse": route.get("sparse", 0.2),
                "dense": route.get("dense", 0.4),
                "graph": 0.4,  # GraphRAG weight
            })

            # Step 4: Reranking
            print(f"\n[4/5] Reranking {len(fused)} candidates...")
            reranked = self.reranker.rerank(
                analyst_question, fused[:top_k],
                top_k=settings.rerank_top_k,
                min_score=settings.confidence_threshold,
            )

            # Step 5: Context assembly + answer generation
            print(f"\n[5/5] Generating answer...")
            context = self.context_assembler.assemble(reranked["reranked"], analyst_question)
            answer = self.answer_generator.generate(analyst_question, context)
            confidence = self.confidence_scorer.score_all(answer, reranked["reranked"])

            latency_ms = int((time.time() - start_time) * 1000)
            result = {
                "query": analyst_question,
                "answer": answer,
                "confidence": confidence,
                "retrieval_mode": retrieval_mode,
                "retrieval_metadata": {
                    "graphrag_count": len(graphrag_results),
                    "dense_count": len(dense_results),
                    "sparse_count": len(sparse_results),
                    "fused_count": len(fused),
                },
                "reranking_metadata": {
                    "top_k": reranked["top_k"],
                    "dropped": reranked["dropped_count"],
                },
                "latency_ms": latency_ms,
                "pipeline_version": "graphrag_v2",
            }

            run_id = self.audit_logger.log_pipeline_run(analyst_question, result)
            result["run_id"] = run_id

            print(f"\n[M4-GraphRAG] Done in {latency_ms}ms | Confidence: {confidence['overall']}")
            return result

        except Exception as e:
            latency_ms = int((time.time() - start_time) * 1000)
            raise RuntimeError(f"GraphRAG query failed: {e}") from e

    def close(self):
        self.neo4j.close()

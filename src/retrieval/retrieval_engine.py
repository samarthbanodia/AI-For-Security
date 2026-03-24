from concurrent.futures import ThreadPoolExecutor, as_completed

from src.retrieval.sparse_retriever import SparseRetriever
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.rrf_fusion import RRFusion
from src.retrieval.query_router import QueryRouter


class RetrievalEngine:

    def __init__(
        self,
        sparse: SparseRetriever,
        dense: DenseRetriever,
        graph: GraphRetriever,
        fusion: RRFusion,
        router: QueryRouter,
    ):
        self.sparse = sparse
        self.dense = dense
        self.graph = graph
        self.fusion = fusion
        self.router = router

    def retrieve(self, query: str, top_k: int = 80) -> dict:
        route = self.router.classify(query)
        use_hyde = route.get("use_hyde", False)

        # Run all 3 channels in parallel
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(self.sparse.retrieve, query): "sparse",
                executor.submit(self.dense.retrieve, query, top_k, use_hyde): "dense",
                executor.submit(self.graph.retrieve, query): "graph",
            }
            results = {}
            for future in as_completed(futures):
                channel = futures[future]
                try:
                    results[channel] = future.result()
                except Exception as e:
                    print(f"  {channel} retrieval failed: {e}")
                    results[channel] = []

        sparse_results = results.get("sparse", [])
        dense_results = results.get("dense", [])
        graph_results = results.get("graph", [])

        fused = self.fusion.fuse(sparse_results, dense_results, graph_results, {
            "sparse": route["sparse"],
            "dense": route["dense"],
            "graph": route["graph"],
        })

        return {
            "query": query,
            "query_type": route["query_type"],
            "weights": {
                "sparse": route["sparse"],
                "dense": route["dense"],
                "graph": route["graph"],
            },
            "candidates": fused[:top_k],
            "metadata": {
                "sparse_count": len(sparse_results),
                "dense_count": len(dense_results),
                "graph_count": len(graph_results),
                "fused_count": len(fused),
                "hyde_used": use_hyde,
                "query_type": route["query_type"],
                "weights": {
                    "sparse": route["sparse"],
                    "dense": route["dense"],
                    "graph": route["graph"],
                },
            },
        }

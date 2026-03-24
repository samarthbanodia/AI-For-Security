from src.vectorstore.pinecone_client import PineconeClient
from src.vectorstore.encoder import OpenAIBM25Encoder


class SparseRetriever:

    def __init__(self, pinecone_client: PineconeClient, encoder: OpenAIBM25Encoder):
        self.pinecone = pinecone_client
        self.encoder = encoder

    def retrieve(self, query: str, top_k: int = 80) -> list[dict]:
        encoded = self.encoder.encode_single(query)

        # Pure sparse: alpha=0.0, zero dense vector
        zero_dense = [0.0] * 1536

        results = self.pinecone.query(
            dense_vector=zero_dense,
            sparse_vector=encoded["sparse"],
            top_k=top_k,
            alpha=0.0,
        )

        enriched = [
            {**r, "channel": "sparse", "rank": i + 1}
            for i, r in enumerate(results)
        ]
        print(f"Sparse retrieval: {len(enriched)} results for query")
        return enriched

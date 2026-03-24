from src.vectorstore.pinecone_client import PineconeClient
from src.vectorstore.encoder import OpenAIBM25Encoder
from src.retrieval.hyde import HyDEGenerator


class DenseRetriever:

    def __init__(self, pinecone_client: PineconeClient, encoder: OpenAIBM25Encoder, hyde: HyDEGenerator):
        self.pinecone = pinecone_client
        self.encoder = encoder
        self.hyde = hyde

    def retrieve(self, query: str, top_k: int = 80, use_hyde: bool = False) -> list[dict]:
        enhanced_query = self.hyde.generate(query) if use_hyde else query
        encoded = self.encoder.encode_single(enhanced_query)

        results = self.pinecone.query(
            dense_vector=encoded["dense"],
            top_k=top_k,
            alpha=1.0,
        )

        enriched = [
            {**r, "channel": "dense", "rank": i + 1, "hyde_used": use_hyde}
            for i, r in enumerate(results)
        ]
        print(f"Dense retrieval: {len(enriched)} results (HyDE: {use_hyde})")
        return enriched

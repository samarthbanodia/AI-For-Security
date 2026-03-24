import os
from src.config import settings

BM25_PARAMS_PATH = "./data/bm25_params.json"


class OpenAIBM25Encoder:

    def __init__(self):
        from openai import OpenAI
        from pinecone_text.sparse import BM25Encoder
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_embedding_model
        self.bm25 = BM25Encoder()
        self._bm25_fitted = False
        # Auto-load saved BM25 params if available (for retrieval time)
        if os.path.exists(BM25_PARAMS_PATH):
            self.bm25 = BM25Encoder().load(BM25_PARAMS_PATH)
            self._bm25_fitted = True
            print(f"BM25 params loaded from {BM25_PARAMS_PATH}")
        print("OpenAI + BM25 encoder initialized")

    def fit_bm25(self, corpus: list[str]):
        self.bm25.fit(corpus)
        os.makedirs(os.path.dirname(BM25_PARAMS_PATH), exist_ok=True)
        self.bm25.dump(BM25_PARAMS_PATH)
        self._bm25_fitted = True
        print(f"BM25 fitted on {len(corpus)} documents, saved to {BM25_PARAMS_PATH}")

    def _openai_embed(self, texts: list[str]) -> list[list[float]]:
        results = []
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            response = self.client.embeddings.create(input=batch, model=self.model)
            results.extend([d.embedding for d in response.data])
        return results

    def encode_single(self, text: str) -> dict:
        """For query time — uses BM25 encode_queries."""
        dense = self._openai_embed([text])[0]
        sparse = self.bm25.encode_queries(text)
        return {"dense": dense, "sparse": sparse}

    def encode_batch(self, texts: list[str]) -> list[dict]:
        """For index time — uses BM25 encode_documents."""
        try:
            from tqdm import tqdm
            text_iter = tqdm(range(0, len(texts), 100), desc="Encoding (OpenAI)")
        except ImportError:
            text_iter = range(0, len(texts), 100)

        dense_vecs = self._openai_embed(texts)
        sparse_vecs = self.bm25.encode_documents(texts)
        return [
            {"dense": dense, "sparse": sparse}
            for dense, sparse in zip(dense_vecs, sparse_vecs)
        ]

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from src.config import settings

QUERY_TIMEOUT_SECS = 12   # abort Pinecone query if it takes longer than this


class PineconeClient:

    def __init__(self):
        from pinecone import Pinecone
        self.pc = Pinecone(api_key=settings.pinecone_api_key)
        self.index_name = settings.pinecone_index_name
        self.index = None

    def create_index_if_not_exists(self):
        from pinecone import ServerlessSpec

        existing = [idx.name for idx in self.pc.list_indexes()]
        if self.index_name not in existing:
            print(f"Creating Pinecone index '{self.index_name}'...")
            self.pc.create_index(
                name=self.index_name,
                dimension=1536,
                metric="dotproduct",
                spec=ServerlessSpec(cloud="aws", region=settings.pinecone_environment),
            )
            # Poll until ready
            while True:
                desc = self.pc.describe_index(self.index_name)
                if desc.status.get("ready", False):
                    break
                print("  Waiting for index to be ready...")
                time.sleep(5)
        else:
            print(f"Pinecone index '{self.index_name}' already exists")

        self.index = self.pc.Index(self.index_name)
        print(f"Pinecone index ready: {self.index_name}")

    def upsert_batch(self, vectors: list[dict], namespace: str = ""):
        if not self.index:
            raise RuntimeError("Call create_index_if_not_exists() first")

        batch_size = 100
        total = len(vectors)
        for i in range(0, total, batch_size):
            batch = vectors[i : i + batch_size]
            self.index.upsert(vectors=batch, namespace=namespace)
            print(f"  Upserted {min(i + batch_size, total)}/{total}")

    def query(
        self,
        dense_vector: list[float],
        sparse_vector: dict = None,
        top_k: int = 80,
        alpha: float = 0.5,
        namespace: str = "",
        filter: dict = None,
    ) -> list[dict]:
        if not self.index:
            raise RuntimeError("Call create_index_if_not_exists() first")

        kwargs = {
            "vector": dense_vector,
            "top_k": top_k,
            "alpha": alpha,
            "include_metadata": True,
        }
        if sparse_vector and sparse_vector.get("indices"):
            kwargs["sparse_vector"] = sparse_vector
        if namespace:
            kwargs["namespace"] = namespace
        if filter:
            kwargs["filter"] = filter

        def _do_query():
            return self.index.query(**kwargs)

        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                future = ex.submit(_do_query)
                result = future.result(timeout=QUERY_TIMEOUT_SECS)
        except FuturesTimeout:
            print(f"  [Pinecone] Query timed out after {QUERY_TIMEOUT_SECS}s — returning empty results")
            return []
        except Exception as e:
            print(f"  [Pinecone] Query failed: {e} — returning empty results")
            return []

        return [
            {"id": m.id, "score": m.score, "metadata": m.metadata or {}}
            for m in result.matches
        ]

    def delete_all(self, namespace: str = ""):
        if not self.index:
            raise RuntimeError("Call create_index_if_not_exists() first")
        self.index.delete(delete_all=True, namespace=namespace)
        print(f"Deleted all vectors in namespace '{namespace}'")

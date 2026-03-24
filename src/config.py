from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    # OpenAI
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-2024-11-20", alias="OPENAI_MODEL")
    openai_embedding_model: str = Field(default="text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL")

    # Pinecone
    pinecone_api_key: str = Field(default="", alias="PINECONE_API_KEY")
    pinecone_index_name: str = Field(default="graphrag-cyber", alias="PINECONE_INDEX_NAME")
    pinecone_environment: str = Field(default="us-east-1", alias="PINECONE_ENVIRONMENT")

    # Neo4j
    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field(default="neo4j", alias="NEO4J_PASSWORD")

    # MITRE
    mitre_stix_path: str = Field(default="./data/mitre/enterprise-attack.json", alias="MITRE_STIX_PATH")
    mitre_version: str = Field(default="v16.0", alias="MITRE_VERSION")

    # Pipeline settings
    chunk_size: int = Field(default=500, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=80, alias="CHUNK_OVERLAP")
    retrieval_top_k: int = Field(default=80, alias="RETRIEVAL_TOP_K")
    rerank_top_k: int = Field(default=10, alias="RERANK_TOP_K")
    confidence_threshold: float = Field(default=0.35, alias="CONFIDENCE_THRESHOLD")
    bge_model_name: str = Field(default="BAAI/bge-m3", alias="BGE_MODEL_NAME")

    # Audit
    audit_log_path: str = Field(default="./data/audit.jsonl", alias="AUDIT_LOG_PATH")

    model_config = {"env_file": ".env", "populate_by_name": True, "extra": "ignore"}


settings = Settings()

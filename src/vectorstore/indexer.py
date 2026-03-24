import json
import os

from src.ingest.mitre_models import MitreTechnique, MitreThreatActor, MitreMalware, MitreTool, MitreMitigation, MitreRelationship
from src.ingest.mitre_text_builder import MitreTextBuilder
from src.vectorstore.pinecone_client import PineconeClient
from src.vectorstore.encoder import OpenAIBM25Encoder


class PineconeIndexer:

    def __init__(self, pinecone_client: PineconeClient, encoder: OpenAIBM25Encoder):
        self.pinecone = pinecone_client
        self.encoder = encoder

    def index_mitre_data(self, processed_dir: str):
        print("\n=== Indexing MITRE data into Pinecone ===")
        items = []

        # Techniques
        path = os.path.join(processed_dir, "mitre_techniques.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for d in data:
                t = MitreTechnique(**d)
                text = MitreTextBuilder.technique_to_text(t)
                items.append(("mitre_technique", t.mitre_id, t.name, "MITRE_STIX", text))

        # Threat Actors
        path = os.path.join(processed_dir, "mitre_actors.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for d in data:
                a = MitreThreatActor(**d)
                text = MitreTextBuilder.actor_to_text(a)
                items.append(("mitre_actor", a.mitre_id, a.name, "MITRE_STIX", text))

        # Malware
        path = os.path.join(processed_dir, "mitre_malware.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for d in data:
                m = MitreMalware(**d)
                text = MitreTextBuilder.malware_to_text(m)
                items.append(("mitre_malware", m.mitre_id, m.name, "MITRE_STIX", text))

        # Tools
        path = os.path.join(processed_dir, "mitre_tools.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for d in data:
                t = MitreTool(**d)
                text = MitreTextBuilder.tool_to_text(t)
                items.append(("mitre_tool", t.mitre_id, t.name, "MITRE_STIX", text))

        # Mitigations
        path = os.path.join(processed_dir, "mitre_mitigations.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for d in data:
                m = MitreMitigation(**d)
                text = MitreTextBuilder.mitigation_to_text(m)
                items.append(("mitre_mitigation", m.mitre_id, m.name, "MITRE_STIX", text))

        # Relationships (procedure examples) — skip for Pinecone; stored in Neo4j graph instead
        # Uncomment below to include ~18K procedure examples (adds ~3hrs encoding on CPU):
        # path = os.path.join(processed_dir, "mitre_relationships.json")
        # if os.path.exists(path): ...

        print(f"Encoding {len(items)} MITRE entities...")
        texts = [item[4] for item in items]
        encoded = self.encoder.encode_batch(texts)

        vectors = []
        for (node_type, mitre_id, name, source, text), enc in zip(items, encoded):
            vec_id = f"{node_type}_{mitre_id}".replace(".", "_").replace(" ", "_")[:512]
            vectors.append({
                "id": vec_id,
                "values": enc["dense"],
                "sparse_values": enc["sparse"],
                "metadata": {
                    "node_type": node_type,
                    "mitre_id": mitre_id,
                    "name": name,
                    "source": source,
                    "text_preview": text[:300],
                },
            })

        self.pinecone.upsert_batch(vectors)
        print(f"Indexed {len(vectors)} MITRE entities into Pinecone")

    def index_report_chunks(self, report_json_path: str, chunks: list[dict]):
        print(f"\n=== Indexing report chunks from {report_json_path} ===")
        texts = [c["text"] for c in chunks]
        encoded = self.encoder.encode_batch(texts)

        vectors = []
        for chunk, enc in zip(chunks, encoded):
            vectors.append({
                "id": chunk["chunk_id"],
                "values": enc["dense"],
                "sparse_values": enc["sparse"],
                "metadata": {
                    "node_type": "ReportChunk",
                    "doc_id": chunk["doc_id"],
                    "chunk_index": chunk["chunk_index"],
                    "source": "REPORT_NLP",
                    "text_preview": chunk["text"][:300],
                },
            })

        self.pinecone.upsert_batch(vectors)
        print(f"Indexed {len(vectors)} report chunks into Pinecone")

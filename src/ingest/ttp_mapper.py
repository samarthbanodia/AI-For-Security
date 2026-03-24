import json
import numpy as np
from typing import Optional

from src.config import settings
from src.ingest.mitre_models import MitreTechnique
from src.ingest.mitre_text_builder import MitreTextBuilder
from src.ingest.report_models import ChunkExtractionResult


class TTPMapper:

    def __init__(self, mitre_techniques: list[MitreTechnique]):
        from FlagEmbedding import BGEM3FlagModel
        self.model = BGEM3FlagModel(settings.bge_model_name, use_fp16=True)
        self.mitre_techniques = mitre_techniques

        texts = [MitreTextBuilder.technique_to_text(t) for t in mitre_techniques]
        print(f"Encoding {len(texts)} MITRE technique embeddings...")
        output = self.model.encode(texts, return_dense=True, return_sparse=False, return_colbert_vecs=False, batch_size=32)
        self.technique_embeddings = np.array(output["dense_vecs"])
        print(f"TTP Mapper loaded {len(texts)} technique embeddings")

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a_norm = a / (np.linalg.norm(a) + 1e-10)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
        return b_norm @ a_norm

    def map_attack_type(self, attack_description: str, threshold: float = 0.72) -> Optional[str]:
        output = self.model.encode(
            attack_description,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        query_vec = np.array(output["dense_vecs"])
        scores = self._cosine_similarity(query_vec, self.technique_embeddings)
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])

        if best_score >= threshold:
            matched = self.mitre_techniques[best_idx]
            return matched.mitre_id
        else:
            print(f"  UNMAPPED: '{attack_description[:60]}' (best score: {best_score:.3f})")
            return None

    def enrich_extraction_results(
        self, results: list[ChunkExtractionResult]
    ) -> list[ChunkExtractionResult]:
        for result in results:
            for attack_type in result.attack_types:
                if attack_type.mitre_technique_id is None:
                    query = f"{attack_type.name} {attack_type.description}"
                    mapped_id = self.map_attack_type(query)
                    if mapped_id:
                        attack_type.mitre_technique_id = mapped_id
        return results

    @classmethod
    def from_processed_dir(cls, processed_dir: str = "data/processed") -> "TTPMapper":
        with open(f"{processed_dir}/mitre_techniques.json", encoding="utf-8") as f:
            raw = json.load(f)
        techniques = [MitreTechnique(**t) for t in raw]
        return cls(techniques)

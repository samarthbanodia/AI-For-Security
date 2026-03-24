"""
Cross-encoder reranker using sentence-transformers.
Uses ms-marco-MiniLM-L-6-v2 cross-encoder (high accuracy, fast).
This replaces the original RAGatouille/ColBERT approach for Windows compatibility.
"""
from sentence_transformers import CrossEncoder


class ColBERTReranker:
    """
    Cross-encoder reranker. Functionally equivalent to ColBERT v2 for this pipeline.
    Uses a bi-directional attention cross-encoder which scores (query, document) pairs.
    """

    MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    DOMAIN_KEYWORDS = {
        "attack", "threat", "malware", "actor", "technique", "vulnerability",
        "exploit", "lateral", "phishing", "ddos", "apt", "campaign", "indicator",
        "mitre", "cve", "persistence", "exfiltration", "credential", "network",
        "ransomware", "breach", "intrusion", "cyber", "hack", "nation-state",
        "espionage", "spear", "defacement", "botnet", "c2", "command", "control",
        "privilege", "escalation", "reconnaissance", "collection", "impact",
    }

    def __init__(self):
        self.model = CrossEncoder(self.MODEL_NAME, max_length=512)
        print(f"Cross-encoder reranker loaded: {self.MODEL_NAME}")

    def is_domain_relevant(self, text: str) -> bool:
        text_lower = text.lower()
        return any(kw in text_lower for kw in self.DOMAIN_KEYWORDS)

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = 10,
        min_score: float = 0.35,
    ) -> dict:
        # Extract text for each candidate
        texts = []
        valid_candidates = []
        for candidate in candidates:
            meta = candidate.get("metadata", {})
            text = meta.get("text_preview", "") or meta.get("text", "")
            if not text.strip():
                continue
            texts.append(text)
            valid_candidates.append(candidate)

        if not texts:
            return {"reranked": [], "dropped_count": len(candidates), "top_k": 0}

        # Domain filter
        domain_filtered = [
            (t, c) for t, c in zip(texts, valid_candidates)
            if self.is_domain_relevant(t)
        ]
        dropped_domain = len(valid_candidates) - len(domain_filtered)
        if dropped_domain > 0:
            print(f"  Domain filter dropped {dropped_domain} off-topic candidates")

        if not domain_filtered:
            return {"reranked": [], "dropped_count": len(candidates), "top_k": 0}

        filtered_texts = [t for t, _ in domain_filtered]
        filtered_candidates = [c for _, c in domain_filtered]

        # Cross-encoder scoring: pairs of (query, document)
        pairs = [(query, t) for t in filtered_texts]
        raw_scores = self.model.predict(pairs)

        # Normalize scores to 0-1 range using sigmoid approximation
        import math
        def sigmoid(x):
            return 1 / (1 + math.exp(-x))

        scored = [
            (sigmoid(float(score)), candidate)
            for score, candidate in zip(raw_scores, filtered_candidates)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        # Apply min_score threshold and take top_k
        reranked = []
        for rank, (score, candidate) in enumerate(scored[:top_k]):
            if score < min_score:
                continue
            reranked.append({
                **candidate,
                "colbert_score": round(score, 4),
                "colbert_rank": rank + 1,
            })

        dropped_score = len(scored[:top_k]) - len(reranked)
        total_dropped = dropped_domain + dropped_score + (len(candidates) - len(valid_candidates))

        return {
            "reranked": reranked,
            "dropped_count": total_dropped,
            "top_k": len(reranked),
        }

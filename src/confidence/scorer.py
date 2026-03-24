import re
from datetime import datetime, timezone


class ConfidenceScorer:

    WEIGHTS = {
        "src_quality":    0.30,
        "src_diversity":  0.20,
        "mitre_align":    0.25,
        "recency":        0.15,
        "evidence_depth": 0.10,
    }

    SOURCE_QUALITY = {
        "MITRE_STIX":  1.00,
        "ISAC":        0.85,
        "REPORT_NLP":  0.70,
        "INFERRED":    0.40,
        "UNKNOWN":     0.25,
    }

    DIVERSITY_MAP = {1: 0.40, 2: 0.65, 3: 0.85}
    DIVERSITY_DEFAULT = 1.00  # 4+ sources

    def score_claim(self, claim: dict, retrieved_candidates: list[dict]) -> dict:
        source_type = claim.get("source_type", "UNKNOWN")
        source_id = claim.get("source_id", "")
        supporting_evidence = claim.get("supporting_evidence", "")
        claim_id = claim.get("claim_id", "claim_unknown")

        # 1. Source Quality
        sq = self.SOURCE_QUALITY.get(source_type, self.SOURCE_QUALITY["UNKNOWN"])

        # 2. Source Diversity: how many distinct source docs mention key entities
        claim_keywords = set(re.findall(r"\b[A-Z][A-Za-z0-9]+\b", claim.get("claim", "")))
        distinct_sources = set()
        for candidate in retrieved_candidates:
            meta = candidate.get("metadata", {})
            text = meta.get("text_preview", "").lower()
            if any(kw.lower() in text for kw in claim_keywords):
                doc_id = meta.get("doc_id") or meta.get("source") or meta.get("mitre_id", "")
                if doc_id:
                    distinct_sources.add(doc_id)

        n_sources = len(distinct_sources)
        sd = self.DIVERSITY_MAP.get(n_sources, self.DIVERSITY_DEFAULT if n_sources >= 4 else 0.40)

        # 3. MITRE Alignment
        if re.search(r"\bT\d{4}(?:\.\d{3})?\b", source_id or ""):
            ma = 1.00  # exact MITRE technique reference
        elif re.search(r"\bT\d{4}(?:\.\d{3})?\b", supporting_evidence or ""):
            ma = 0.70  # inferred from evidence
        else:
            ma = 0.25  # no MITRE reference

        # 4. Recency (using ingestion date as proxy — today for freshly ingested reports)
        # Since we don't track ingestion dates per claim, use a reasonable default
        if source_type == "REPORT_NLP":
            recency = 0.90  # assume recent report
        elif source_type == "MITRE_STIX":
            recency = 0.80  # MITRE updated periodically
        else:
            recency = 0.60

        # 5. Evidence Depth
        # Check if the claim comes from a direct graph edge
        if any(c.get("channel") == "graph" for c in retrieved_candidates if
               c.get("metadata", {}).get("mitre_id") == source_id):
            ed = 1.00  # direct graph edge
        elif source_type in ("MITRE_STIX", "REPORT_NLP"):
            ed = 0.70  # text-based evidence
        else:
            ed = 0.40  # inferred

        overall = (
            self.WEIGHTS["src_quality"] * sq
            + self.WEIGHTS["src_diversity"] * sd
            + self.WEIGHTS["mitre_align"] * ma
            + self.WEIGHTS["recency"] * recency
            + self.WEIGHTS["evidence_depth"] * ed
        )

        label = (
            "HIGH" if overall >= 0.85
            else "MEDIUM-HIGH" if overall >= 0.65
            else "MEDIUM" if overall >= 0.45
            else "LOW" if overall >= 0.25
            else "VERY LOW"
        )

        return {
            "claim_id": claim_id,
            "overall_score": round(overall, 3),
            "label": label,
            "components": {
                "src_quality": round(sq, 3),
                "src_diversity": round(sd, 3),
                "mitre_align": round(ma, 3),
                "recency": round(recency, 3),
                "evidence_depth": round(ed, 3),
            },
            "weights": self.WEIGHTS,
        }

    def score_all(self, answer: dict, candidates: list[dict]) -> dict:
        claims = answer.get("claims", [])
        if not claims:
            return {"per_claim": [], "overall": 0.5, "label": "MEDIUM"}

        per_claim = [self.score_claim(c, candidates) for c in claims]
        overall = sum(c["overall_score"] for c in per_claim) / len(per_claim)

        label = (
            "HIGH" if overall >= 0.85
            else "MEDIUM-HIGH" if overall >= 0.65
            else "MEDIUM" if overall >= 0.45
            else "LOW" if overall >= 0.25
            else "VERY LOW"
        )

        return {
            "per_claim": per_claim,
            "overall": round(overall, 3),
            "label": label,
        }

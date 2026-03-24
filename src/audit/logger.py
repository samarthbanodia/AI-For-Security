import json
import os
import uuid
from datetime import datetime, timezone

from src.config import settings


class AuditLogger:

    def __init__(self):
        self.path = settings.audit_log_path
        os.makedirs(os.path.dirname(self.path) if os.path.dirname(self.path) else ".", exist_ok=True)

    def log_pipeline_run(self, query: str, full_result: dict) -> str:
        run_id = str(uuid.uuid4())[:8]

        record = {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "query_type": full_result.get("retrieval_metadata", {}).get("query_type"),
            "channel_weights": full_result.get("retrieval_metadata", {}).get("weights"),
            "retrieval_counts": {
                "sparse": full_result.get("retrieval_metadata", {}).get("sparse_count", 0),
                "dense": full_result.get("retrieval_metadata", {}).get("dense_count", 0),
                "graph": full_result.get("retrieval_metadata", {}).get("graph_count", 0),
                "fused": full_result.get("retrieval_metadata", {}).get("fused_count", 0),
            },
            "reranking": full_result.get("reranking_metadata", {}),
            "confidence_overall": full_result.get("confidence", {}).get("overall", 0.0),
            "confidence_label": full_result.get("confidence", {}).get("label", "UNKNOWN"),
            "per_claim_confidence": full_result.get("confidence", {}).get("per_claim", []),
            "answer_summary": (full_result.get("answer", {}) or {}).get("summary", "")[:300],
            "latency_ms": full_result.get("latency_ms", 0),
            "hyde_used": full_result.get("retrieval_metadata", {}).get("hyde_used", False),
            "error": full_result.get("error"),
        }

        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return run_id

    def get_recent(self, n: int = 10) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        with open(self.path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        records = []
        for line in lines[-n:]:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return list(reversed(records))

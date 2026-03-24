import json
import re
import os
from src.ingest.report_models import ChunkExtractionResult


def _normalize(name: str) -> str:
    """Lowercase, strip punctuation for dedup."""
    return re.sub(r"[^a-z0-9 ]", "", name.lower()).strip()


class ReportAggregator:

    def aggregate(self, chunk_results: list[ChunkExtractionResult], doc_id: str) -> dict:
        # ---- Threat Actors ----
        actor_map: dict[str, dict] = {}
        for cr in chunk_results:
            for a in cr.threat_actors:
                key = _normalize(a.name)
                if key not in actor_map:
                    actor_map[key] = a.model_dump()
                else:
                    existing = actor_map[key]
                    existing["aliases"] = list(set(existing["aliases"] + a.aliases))
                    existing["confidence"] = max(existing["confidence"], a.confidence)
                    existing["evidence"] = existing["evidence"] + " | " + a.evidence

        # ---- Attack Types ----
        attack_map: dict[str, dict] = {}
        for cr in chunk_results:
            for at in cr.attack_types:
                key = at.mitre_technique_id if at.mitre_technique_id else _normalize(at.name)
                if key not in attack_map:
                    attack_map[key] = at.model_dump()
                else:
                    existing = attack_map[key]
                    existing["confidence"] = max(existing["confidence"], at.confidence)

        # ---- Targets ----
        target_map: dict[str, dict] = {}
        for cr in chunk_results:
            for t in cr.targets:
                key = _normalize(t.name) + (t.domain or "")
                if key not in target_map:
                    target_map[key] = t.model_dump()
                else:
                    existing = target_map[key]
                    existing["confidence"] = max(existing["confidence"], t.confidence)

        # ---- Indicators ----
        indicator_map: dict[str, dict] = {}
        for cr in chunk_results:
            for ind in cr.indicators:
                key = f"{ind.type}:{ind.value}"
                if key not in indicator_map:
                    indicator_map[key] = ind.model_dump()
                else:
                    indicator_map[key]["confidence"] = max(indicator_map[key]["confidence"], ind.confidence)

        # ---- Relationships ----
        rel_map: dict[str, dict] = {}
        for cr in chunk_results:
            for r in cr.relationships:
                key = f"{_normalize(r.source_name)}|{r.relationship}|{_normalize(r.target_name)}"
                if key not in rel_map:
                    rel_map[key] = r.model_dump()
                else:
                    rel_map[key]["confidence"] = max(rel_map[key]["confidence"], r.confidence)

        # ---- Impact & Timeline ----
        impact_list = []
        for cr in chunk_results:
            impact_list.extend([i.model_dump() for i in cr.impact])

        timeline_list = []
        for cr in chunk_results:
            timeline_list.extend([t.model_dump() for t in cr.timeline])
        # Sort timeline by date string
        timeline_list.sort(key=lambda x: x.get("date", ""))

        aggregated = {
            "doc_id": doc_id,
            "threat_actors": list(actor_map.values()),
            "attack_types": list(attack_map.values()),
            "targets": list(target_map.values()),
            "indicators": list(indicator_map.values()),
            "impact": impact_list,
            "timeline": timeline_list,
            "relationships": list(rel_map.values()),
        }

        print(f"\n=== Aggregated Report {doc_id} ===")
        for k in ["threat_actors", "attack_types", "targets", "indicators", "relationships"]:
            print(f"  {k}: {len(aggregated[k])}")

        os.makedirs("data/processed", exist_ok=True)
        output_path = f"data/processed/report_{doc_id}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(aggregated, f, indent=2, ensure_ascii=False)
        print(f"  Saved to {output_path}")

        return aggregated

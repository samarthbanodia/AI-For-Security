from src.ingest.mitre_models import (
    MitreTechnique, MitreThreatActor, MitreMalware,
    MitreTool, MitreMitigation, MitreRelationship
)


class MitreTextBuilder:

    @staticmethod
    def technique_to_text(t: MitreTechnique) -> str:
        return (
            f"[{t.mitre_id}] {t.name}\n"
            f"Tactics: {', '.join(t.tactic_ids)}\n"
            f"Platforms: {', '.join(t.platforms)}\n"
            f"Description: {t.description}\n"
            f"Data Sources: {', '.join(t.data_sources)}\n"
            f"Detection: {t.detection_guidance}"
        )

    @staticmethod
    def actor_to_text(a: MitreThreatActor) -> str:
        aliases = ", ".join(a.aliases) if a.aliases else "none"
        return (
            f"[{a.mitre_id}] {a.name} (also known as: {aliases})\n"
            f"Description: {a.description}"
        )

    @staticmethod
    def malware_to_text(m: MitreMalware) -> str:
        aliases = ", ".join(m.aliases) if m.aliases else "none"
        return (
            f"[{m.mitre_id}] {m.name} (aliases: {aliases})\n"
            f"Platforms: {', '.join(m.platforms)}\n"
            f"Description: {m.description}"
        )

    @staticmethod
    def tool_to_text(t: MitreTool) -> str:
        return (
            f"[{t.mitre_id}] {t.name}\n"
            f"Description: {t.description}"
        )

    @staticmethod
    def mitigation_to_text(m: MitreMitigation) -> str:
        return (
            f"[{m.mitre_id}] {m.name}\n"
            f"Description: {m.description}"
        )

    @staticmethod
    def relationship_to_text(r: MitreRelationship) -> str:
        if not r.description:
            return ""
        return (
            f"PROCEDURE: {r.source_mitre_id} {r.rel_type} {r.target_mitre_id}\n"
            f"{r.description}"
        )

    @classmethod
    def build_all_texts(cls, parsed_data: dict) -> list[dict]:
        results = []

        for t in parsed_data.get("techniques", []):
            text = cls.technique_to_text(t)
            if text.strip():
                results.append({
                    "id": f"mitre_technique_{t.mitre_id}",
                    "text": text,
                    "node_type": "Technique",
                    "mitre_id": t.mitre_id,
                    "metadata": {
                        "name": t.name,
                        "source": t.source,
                        "is_subtechnique": t.is_subtechnique,
                        "platforms": t.platforms,
                        "tactic_ids": t.tactic_ids,
                    }
                })

        for a in parsed_data.get("threat_actors", []):
            text = cls.actor_to_text(a)
            if text.strip():
                results.append({
                    "id": f"mitre_actor_{a.mitre_id}",
                    "text": text,
                    "node_type": "ThreatActor",
                    "mitre_id": a.mitre_id,
                    "metadata": {
                        "name": a.name,
                        "source": a.source,
                        "aliases": a.aliases,
                    }
                })

        for m in parsed_data.get("malware", []):
            text = cls.malware_to_text(m)
            if text.strip():
                results.append({
                    "id": f"mitre_malware_{m.mitre_id}",
                    "text": text,
                    "node_type": "Malware",
                    "mitre_id": m.mitre_id,
                    "metadata": {
                        "name": m.name,
                        "source": m.source,
                        "platforms": m.platforms,
                    }
                })

        for t in parsed_data.get("tools", []):
            text = cls.tool_to_text(t)
            if text.strip():
                results.append({
                    "id": f"mitre_tool_{t.mitre_id}",
                    "text": text,
                    "node_type": "Tool",
                    "mitre_id": t.mitre_id,
                    "metadata": {
                        "name": t.name,
                        "source": t.source,
                    }
                })

        for m in parsed_data.get("mitigations", []):
            text = cls.mitigation_to_text(m)
            if text.strip():
                results.append({
                    "id": f"mitre_mitigation_{m.mitre_id}",
                    "text": text,
                    "node_type": "Mitigation",
                    "mitre_id": m.mitre_id,
                    "metadata": {
                        "name": m.name,
                        "source": m.source,
                    }
                })

        for r in parsed_data.get("relationships", []):
            text = cls.relationship_to_text(r)
            if text.strip():
                results.append({
                    "id": f"mitre_rel_{r.rel_id[-8:]}",
                    "text": text,
                    "node_type": "Relationship",
                    "mitre_id": f"{r.source_mitre_id}__{r.target_mitre_id}",
                    "metadata": {
                        "source": r.source,
                        "rel_type": r.rel_type,
                        "source_mitre_id": r.source_mitre_id,
                        "target_mitre_id": r.target_mitre_id,
                    }
                })

        print(f"Built {len(results)} text representations for embedding")
        return results

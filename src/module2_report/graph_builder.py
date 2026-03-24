"""
Module 2 - CTI Graph Builder
==============================
Aggregates per-chunk extraction results into a unified CTIDocumentGraph.

Deduplication strategy:
  - Entities with same canonical name (lowercased + stripped) are merged
  - Confidence = max across all mentions
  - Aliases are unioned
  - Evidence = most confident chunk's evidence
  - source_chunks = all chunk IDs where entity appeared

Relationship deduplication:
  - Same (source_name, relationship, target_name) → keep highest confidence
"""

from __future__ import annotations
import re
from collections import defaultdict

from src.module2_report.cti_models import (
    CTIChunkResult, CTIDocumentGraph,
    CTIThreatActor, CTIIntrusionSet, CTIAttackCampaign,
    CTITool, CTIMalware, CTIVulnerability, CTIThreatObject,
    CTIIndicator, CTIAttackStep, CTITimelineEvent, CTIImpact,
    CTIRelationship,
)


def _canonical(name: str) -> str:
    """Normalize entity name for deduplication."""
    return re.sub(r"\s+", " ", name.strip().lower())


def _merge_aliases(existing: list[str], new: list[str]) -> list[str]:
    seen = set(a.strip().lower() for a in existing)
    merged = list(existing)
    for a in new:
        if a.strip().lower() not in seen:
            merged.append(a)
            seen.add(a.strip().lower())
    return merged


class CTIGraphBuilder:
    """Builds a deduplicated CTIDocumentGraph from chunk-level results."""

    def build(
        self,
        doc_id: str,
        doc_title: str,
        source_file: str,
        chunk_results: list[CTIChunkResult],
    ) -> CTIDocumentGraph:
        print(f"\n[M2] Building CTI document graph for: {doc_id}")

        # ── Threat Actors ─────────────────────────────────────────────────────
        ta_map: dict[str, CTIThreatActor] = {}
        for cr in chunk_results:
            for ta in cr.threat_actors:
                key = _canonical(ta.name)
                if key not in ta_map:
                    ta_map[key] = ta.model_copy(deep=True)
                    ta_map[key].source_chunks = [cr.chunk_id]
                else:
                    existing = ta_map[key]
                    if ta.confidence > existing.confidence:
                        existing.confidence = ta.confidence
                        existing.evidence = ta.evidence
                    existing.aliases = _merge_aliases(existing.aliases, ta.aliases)
                    if cr.chunk_id not in existing.source_chunks:
                        existing.source_chunks.append(cr.chunk_id)
                    if ta.nation_state and not existing.nation_state:
                        existing.nation_state = ta.nation_state
                    if ta.motivation != "unknown" and existing.motivation == "unknown":
                        existing.motivation = ta.motivation

        # ── Intrusion Sets ────────────────────────────────────────────────────
        is_map: dict[str, CTIIntrusionSet] = {}
        for cr in chunk_results:
            for entity in cr.intrusion_sets:
                key = _canonical(entity.name)
                if key not in is_map:
                    is_map[key] = entity.model_copy(deep=True)
                    is_map[key].source_chunks = [cr.chunk_id]
                else:
                    ex = is_map[key]
                    if entity.confidence > ex.confidence:
                        ex.confidence = entity.confidence
                        ex.evidence = entity.evidence
                    ex.aliases = _merge_aliases(ex.aliases, entity.aliases)
                    if cr.chunk_id not in ex.source_chunks:
                        ex.source_chunks.append(cr.chunk_id)

        # ── Attack Campaigns ──────────────────────────────────────────────────
        ac_map: dict[str, CTIAttackCampaign] = {}
        for cr in chunk_results:
            for entity in cr.attack_campaigns:
                key = _canonical(entity.name)
                if key not in ac_map:
                    ac_map[key] = entity.model_copy(deep=True)
                    ac_map[key].source_chunks = [cr.chunk_id]
                else:
                    ex = ac_map[key]
                    if entity.confidence > ex.confidence:
                        ex.confidence = entity.confidence
                        ex.evidence = entity.evidence
                    if entity.start_date and not ex.start_date:
                        ex.start_date = entity.start_date
                    if entity.end_date and not ex.end_date:
                        ex.end_date = entity.end_date
                    if cr.chunk_id not in ex.source_chunks:
                        ex.source_chunks.append(cr.chunk_id)

        # ── Tools ─────────────────────────────────────────────────────────────
        tool_map: dict[str, CTITool] = {}
        for cr in chunk_results:
            for entity in cr.tools:
                key = _canonical(entity.name)
                if key not in tool_map:
                    tool_map[key] = entity.model_copy(deep=True)
                    tool_map[key].source_chunks = [cr.chunk_id]
                else:
                    ex = tool_map[key]
                    if entity.confidence > ex.confidence:
                        ex.confidence = entity.confidence
                        ex.evidence = entity.evidence
                    ex.aliases = _merge_aliases(ex.aliases, entity.aliases)
                    if entity.mitre_software_id and not ex.mitre_software_id:
                        ex.mitre_software_id = entity.mitre_software_id
                    if cr.chunk_id not in ex.source_chunks:
                        ex.source_chunks.append(cr.chunk_id)

        # ── Malware ───────────────────────────────────────────────────────────
        mw_map: dict[str, CTIMalware] = {}
        for cr in chunk_results:
            for entity in cr.malware:
                key = _canonical(entity.name)
                if key not in mw_map:
                    mw_map[key] = entity.model_copy(deep=True)
                    mw_map[key].source_chunks = [cr.chunk_id]
                else:
                    ex = mw_map[key]
                    if entity.confidence > ex.confidence:
                        ex.confidence = entity.confidence
                        ex.evidence = entity.evidence
                    ex.aliases = _merge_aliases(ex.aliases, entity.aliases)
                    if entity.mitre_software_id and not ex.mitre_software_id:
                        ex.mitre_software_id = entity.mitre_software_id
                    for p in entity.platforms:
                        if p not in ex.platforms:
                            ex.platforms.append(p)
                    if cr.chunk_id not in ex.source_chunks:
                        ex.source_chunks.append(cr.chunk_id)

        # ── Vulnerabilities ───────────────────────────────────────────────────
        vul_map: dict[str, CTIVulnerability] = {}
        for cr in chunk_results:
            for entity in cr.vulnerabilities:
                # Prefer CVE ID as key if available
                key = _canonical(entity.cve_id or entity.name)
                if key not in vul_map:
                    vul_map[key] = entity.model_copy(deep=True)
                    vul_map[key].source_chunks = [cr.chunk_id]
                else:
                    ex = vul_map[key]
                    if entity.confidence > ex.confidence:
                        ex.confidence = entity.confidence
                        ex.evidence = entity.evidence
                    if entity.cvss_score and (not ex.cvss_score or entity.cvss_score > ex.cvss_score):
                        ex.cvss_score = entity.cvss_score
                    for p in entity.affected_products:
                        if p not in ex.affected_products:
                            ex.affected_products.append(p)
                    if cr.chunk_id not in ex.source_chunks:
                        ex.source_chunks.append(cr.chunk_id)

        # ── Threat Objects (Targets) ──────────────────────────────────────────
        tob_map: dict[str, CTIThreatObject] = {}
        for cr in chunk_results:
            for entity in cr.threat_objects:
                key = _canonical(entity.name)
                if key not in tob_map:
                    tob_map[key] = entity.model_copy(deep=True)
                    tob_map[key].source_chunks = [cr.chunk_id]
                else:
                    ex = tob_map[key]
                    if entity.confidence > ex.confidence:
                        ex.confidence = entity.confidence
                        ex.evidence = entity.evidence
                    if entity.domain and not ex.domain:
                        ex.domain = entity.domain
                    if entity.ip and not ex.ip:
                        ex.ip = entity.ip
                    if entity.country and not ex.country:
                        ex.country = entity.country
                    if cr.chunk_id not in ex.source_chunks:
                        ex.source_chunks.append(cr.chunk_id)

        # ── Indicators ───────────────────────────────────────────────────────
        ioc_map: dict[str, CTIIndicator] = {}
        for cr in chunk_results:
            for entity in cr.indicators:
                key = f"{entity.type}:{_canonical(entity.value)}"
                if key not in ioc_map:
                    ioc_map[key] = entity.model_copy(deep=True)
                    ioc_map[key].source_chunks = [cr.chunk_id]
                else:
                    ex = ioc_map[key]
                    if entity.confidence > ex.confidence:
                        ex.confidence = entity.confidence
                    for m in entity.associated_malware:
                        if m not in ex.associated_malware:
                            ex.associated_malware.append(m)
                    if entity.associated_technique and not ex.associated_technique:
                        ex.associated_technique = entity.associated_technique
                    if cr.chunk_id not in ex.source_chunks:
                        ex.source_chunks.append(cr.chunk_id)

        # ── Attack Steps ─────────────────────────────────────────────────────
        all_steps: list[CTIAttackStep] = []
        seen_steps: set[str] = set()
        for cr in chunk_results:
            for step in cr.attack_steps:
                key = f"{step.sequence}:{_canonical(step.technique_id or step.technique_name)}"
                if key not in seen_steps:
                    all_steps.append(step)
                    seen_steps.add(key)
        all_steps.sort(key=lambda s: s.sequence)

        # ── Timeline ─────────────────────────────────────────────────────────
        all_timeline: list[CTITimelineEvent] = []
        seen_events: set[str] = set()
        for cr in chunk_results:
            for ev in cr.timeline:
                key = _canonical(f"{ev.date}:{ev.event}")
                if key not in seen_events:
                    all_timeline.append(ev)
                    seen_events.add(key)
        all_timeline.sort(key=lambda e: e.date)

        # ── Impact ────────────────────────────────────────────────────────────
        all_impact: list[CTIImpact] = []
        seen_impact: set[str] = set()
        for cr in chunk_results:
            for imp in cr.impact:
                key = _canonical(f"{imp.metric}:{imp.value}")
                if key not in seen_impact:
                    all_impact.append(imp)
                    seen_impact.add(key)

        # ── Relationships ─────────────────────────────────────────────────────
        rel_map: dict[tuple, CTIRelationship] = {}
        for cr in chunk_results:
            for rel in cr.relationships:
                key = (
                    _canonical(rel.source_name),
                    rel.relationship.upper(),
                    _canonical(rel.target_name),
                )
                if key not in rel_map or rel.confidence > rel_map[key].confidence:
                    updated = rel.model_copy(deep=True)
                    updated.source_doc = doc_id
                    rel_map[key] = updated

        graph = CTIDocumentGraph(
            doc_id=doc_id,
            doc_title=doc_title,
            source_file=source_file,
            threat_actors=list(ta_map.values()),
            intrusion_sets=list(is_map.values()),
            attack_campaigns=list(ac_map.values()),
            tools=list(tool_map.values()),
            malware=list(mw_map.values()),
            vulnerabilities=list(vul_map.values()),
            threat_objects=list(tob_map.values()),
            indicators=list(ioc_map.values()),
            attack_steps=all_steps,
            timeline=all_timeline,
            impact=all_impact,
            relationships=list(rel_map.values()),
        )

        print(
            f"[M2] Graph: "
            f"{len(graph.threat_actors)} TA, "
            f"{len(graph.intrusion_sets)} IS, "
            f"{len(graph.attack_campaigns)} AC, "
            f"{len(graph.tools)} TO, "
            f"{len(graph.malware)} MW, "
            f"{len(graph.vulnerabilities)} VUL, "
            f"{len(graph.threat_objects)} TOB, "
            f"{len(graph.indicators)} IoC, "
            f"{len(graph.relationships)} rels"
        )
        return graph

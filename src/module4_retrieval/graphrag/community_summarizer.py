"""
Module 4 - GraphRAG: Community Summarizer
==========================================
For each Louvain community, generates an LLM summary that captures:
  - The dominant theme/focus (tactic, threat actor group, campaign, etc.)
  - Key entities and their roles
  - Attack patterns and relationships
  - Defensive implications

These summaries are stored in Neo4j as CommunityReport nodes and
indexed in Pinecone for semantic search (global GraphRAG context).

Architecture (from Microsoft GraphRAG paper):
  - LOCAL context: k-hop subgraph from seed entities
  - GLOBAL context: community report summaries (hierarchical)
  - HYBRID: fuse both with dense/sparse retrieval
"""

import json
import os
import openai
from src.config import settings
from src.graph.neo4j_client import Neo4jClient


COMMUNITY_SUMMARY_PROMPT = """You are a cybersecurity threat intelligence analyst.
Analyze this cluster of related threat intelligence entities and write a comprehensive summary.

Community ID: {community_id}
Entities ({count} total):
{entity_list}

Write a 2-4 paragraph intelligence summary that covers:
1. The dominant theme or threat actor group represented by this cluster
2. Key attack techniques, tools, malware, and their relationships
3. Targeted sectors, countries, and infrastructure
4. Attribution confidence and any notable indicators of compromise
5. Defensive recommendations for this threat cluster

Write in professional threat intelligence format. Be specific and factual.
Start with a headline/title for this community."""


class CommunitySummarizer:

    def __init__(self, client: Neo4jClient):
        self.client = client
        self.openai_client = openai.OpenAI(api_key=settings.openai_api_key)

    def _format_entity_list(self, members: list[dict]) -> str:
        lines = []
        # Group by label
        by_label: dict[str, list[str]] = {}
        for m in members:
            label = m.get("label", "Unknown")
            name = m.get("name", "")
            mid = m.get("mitre_id", "")
            display = f"{name} [{mid}]" if mid else name
            if display:  # skip nodes with no name
                by_label.setdefault(label, []).append(display)

        for label, names in sorted(by_label.items()):
            lines.append(f"{label}s ({len(names)}): {', '.join(names[:20])}")
            if len(names) > 20:
                lines.append(f"  ... and {len(names)-20} more")
        return "\n".join(lines)

    def summarize_community(self, community_id: int, members: list[dict]) -> str:
        """Generate LLM summary for a single community."""
        if not members:
            return ""

        entity_list = self._format_entity_list(members)
        prompt = COMMUNITY_SUMMARY_PROMPT.format(
            community_id=community_id,
            count=len(members),
            entity_list=entity_list,
        )

        try:
            resp = self.openai_client.chat.completions.create(
                model=settings.openai_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=600,
            )
            summary = resp.choices[0].message.content.strip()
            return summary
        except Exception as e:
            print(f"  [M4-GraphRAG] Warning: community {community_id} summary failed: {e}")
            # Fallback: structured text summary
            lines = [f"Community {community_id} ({len(members)} entities):"]
            by_label: dict[str, list] = {}
            for m in members[:30]:
                by_label.setdefault(m.get("label", "Unknown"), []).append(m.get("name", ""))
            for label, names in by_label.items():
                lines.append(f"  {label}: {', '.join(names[:5])}")
            return "\n".join(lines)

    def store_community_report(self, community_id: int, summary: str, member_count: int):
        """Store community summary as a CommunityReport node in Neo4j."""
        self.client.run(
            "MERGE (cr:CommunityReport {community_id: $cid}) "
            "SET cr.summary=$summary, cr.member_count=$count, "
            "cr.source='MODULE4_GRAPHRAG'",
            {"cid": community_id, "summary": summary, "count": member_count},
        )

    def summarize_all(
        self,
        communities: dict[int, list[dict]],
        min_community_size: int = 3,
        max_communities: int = 200,
    ) -> dict[int, str]:
        """Summarize all communities above a minimum size."""
        print(f"\n[M4-GraphRAG] Summarizing {len(communities)} communities...")

        summaries = {}
        sorted_communities = sorted(
            communities.items(),
            key=lambda x: -len(x[1]),   # largest communities first
        )

        for i, (comm_id, members) in enumerate(sorted_communities):
            if len(members) < min_community_size:
                continue
            if i >= max_communities:
                print(f"  [M4-GraphRAG] Stopping at {max_communities} communities")
                break

            print(f"  Summarizing community {comm_id} ({len(members)} nodes)...")
            summary = self.summarize_community(comm_id, members)
            summaries[comm_id] = summary
            self.store_community_report(comm_id, summary, len(members))

        print(f"[M4-GraphRAG] Generated {len(summaries)} community reports")
        return summaries

    def get_global_context(self, top_k: int = 20) -> str:
        """
        Returns a global context string by aggregating top community summaries.
        Used for global GraphRAG queries (not entity-specific).
        """
        rows = self.client.run(
            "MATCH (cr:CommunityReport) "
            "RETURN cr.community_id as cid, cr.summary as summary, "
            "cr.member_count as count "
            "ORDER BY cr.member_count DESC LIMIT $k",
            {"k": top_k},
        )
        if not rows:
            return ""

        parts = []
        for row in rows:
            parts.append(
                f"=== Community {row['cid']} ({row['count']} entities) ===\n{row['summary']}"
            )
        return "\n\n".join(parts)

    def load_all_summaries(self) -> dict[int, str]:
        rows = self.client.run(
            "MATCH (cr:CommunityReport) "
            "RETURN cr.community_id as cid, cr.summary as summary"
        )
        return {row["cid"]: row["summary"] for row in rows}

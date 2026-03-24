"""
Module 3 - Bridge Builder
===========================
Creates cross-graph bridge edges connecting the report graph (Module 2)
to the MITRE ATT&CK graph (Module 1).

Bridge edge types created:
  1. EXPLOITS_TECHNIQUE  : Vulnerability -> Technique
     (when CVE → MITRE technique mapping is known)
  2. LINKED_TO_CVE       : Indicator -> CVE
     (when IoC is linked to a known CVE)
  3. ATTACK_CHAIN        : ThreatActor -> AttackCampaign -> Technique
     (reconstructs the observable attack chain from report entities)
  4. OBSERVED_USING      : ThreatActor (report) -> Technique (MITRE)
     (propagated via SAME_AS: if report TA SAME_AS MITRE TA, copy USES edges)
  5. CROSS_REF           : AttackCampaign -> Campaign (MITRE)
     (when report campaign matches MITRE campaign by name/semantic)

Also computes and stores graph statistics:
  - Degree centrality for ThreatActor nodes
  - Bridge edge density
"""

from __future__ import annotations
from datetime import datetime, timezone

from src.graph.neo4j_client import Neo4jClient

_NOW = datetime.now(timezone.utc).isoformat()


class BridgeBuilder:

    def __init__(self, client: Neo4jClient):
        self.client = client

    # ── Bridge 1: Vulnerability -> Technique ─────────────────────────────────

    def build_vulnerability_technique_bridges(self) -> int:
        """
        For each Vulnerability with mitre_technique_id set,
        create EXPLOITS_TECHNIQUE edge to the corresponding MITRE technique.
        """
        rows = self.client.run(
            "MATCH (v:Vulnerability) WHERE v.mitre_technique_id IS NOT NULL "
            "AND v.mitre_technique_id <> '' "
            "RETURN v.name as vname, v.mitre_technique_id as tid, "
            "v.confidence as conf, v.source_doc as doc"
        )
        count = 0
        for row in rows:
            try:
                self.client.run(
                    "MATCH (v:Vulnerability {name: $vname}) "
                    "MATCH (t:Technique {mitre_id: $tid}) "
                    "MERGE (v)-[r:EXPLOITS_TECHNIQUE]->(t) "
                    "SET r.confidence=$conf, r.source='MODULE3_BRIDGE', "
                    "r.source_doc=$doc, r.created_at=$now",
                    {
                        "vname": row["vname"], "tid": row["tid"],
                        "conf": row.get("conf") or 0.8,
                        "doc": row.get("doc") or "",
                        "now": _NOW,
                    },
                )
                count += 1
            except Exception:
                pass
        print(f"  [M3] Created {count} EXPLOITS_TECHNIQUE bridges")
        return count

    # ── Bridge 2: Propagate MITRE USES edges via SAME_AS ─────────────────────

    def propagate_uses_via_same_as(self) -> int:
        """
        If report ThreatActor SAME_AS MITRE ThreatActor,
        copy the MITRE USES->Technique edges as OBSERVED_USING edges
        on the report actor.
        """
        result = self.client.run(
            """
            MATCH (report_ta:ThreatActor)-[sa:SAME_AS]->(mitre_ta:ThreatActor)
            WHERE mitre_ta.source = 'MITRE_STIX'
            MATCH (mitre_ta)-[:USES]->(tech:Technique)
            MERGE (report_ta)-[r:OBSERVED_USING]->(tech)
            SET r.confidence = sa.confidence * 0.9,
                r.source = 'MODULE3_BRIDGE',
                r.propagated_via = 'SAME_AS',
                r.created_at = $now
            RETURN count(r) as cnt
            """,
            {"now": _NOW},
        )
        count = result[0]["cnt"] if result else 0
        print(f"  [M3] Propagated {count} OBSERVED_USING edges via SAME_AS")
        return count

    # ── Bridge 3: Attack chain reconstruction ────────────────────────────────

    def build_attack_chain_edges(self) -> int:
        """
        For each (TA CONDUCTED AC) and (AC USES MW/TO) and (MW/TO MAPS_TO Technique),
        create direct TA -[ATTACK_CHAIN]-> Technique edges with full provenance.
        """
        result = self.client.run(
            """
            MATCH (ta:ThreatActor)-[:CONDUCTED]->(ac:AttackCampaign)
            MATCH (ac)-[:USES]->(sw)
            MATCH (sw)-[:MAPS_TO]->(tech:Technique)
            MERGE (ta)-[r:ATTACK_CHAIN]->(tech)
            SET r.via_campaign = ac.name,
                r.via_software = sw.name,
                r.confidence = 0.75,
                r.source = 'MODULE3_BRIDGE',
                r.created_at = $now
            RETURN count(r) as cnt
            """,
            {"now": _NOW},
        )
        count = result[0]["cnt"] if result else 0
        print(f"  [M3] Created {count} ATTACK_CHAIN edges")
        return count

    # ── Bridge 4: Indicator -> CVE linking ───────────────────────────────────

    def link_indicators_to_cves(self) -> int:
        """
        For Vulnerability nodes with cve_id, find matching CVE nodes in M1
        and create SAME_AS edges between them.
        """
        result = self.client.run(
            """
            MATCH (v:Vulnerability) WHERE v.cve_id IS NOT NULL AND v.cve_id <> ''
            MATCH (cve:CVE {cve_id: v.cve_id})
            MERGE (v)-[r:SAME_AS]->(cve)
            SET r.confidence=0.99, r.match_method='cve_id',
                r.source='MODULE3_BRIDGE', r.created_at=$now
            RETURN count(r) as cnt
            """,
            {"now": _NOW},
        )
        count = result[0]["cnt"] if result else 0
        print(f"  [M3] Linked {count} Vulnerability nodes to CVE nodes")
        return count

    # ── Bridge 5: Campaign cross-reference ───────────────────────────────────

    def cross_reference_campaigns(self) -> int:
        """
        Match report AttackCampaign to MITRE Campaign nodes by name similarity.
        """
        report_campaigns = self.client.run(
            "MATCH (ac:AttackCampaign) RETURN ac.name as name"
        )
        mitre_campaigns = self.client.run(
            "MATCH (c:Campaign) WHERE c.source = 'MITRE_STIX' "
            "RETURN c.mitre_id as mid, c.name as name, c.aliases as aliases"
        )

        count = 0
        for rc in report_campaigns:
            rc_name = rc["name"].lower().strip()
            for mc in mitre_campaigns:
                mc_names = [mc["name"].lower()] + [
                    a.lower() for a in (mc.get("aliases") or [])
                ]
                if rc_name in mc_names or any(rc_name in n for n in mc_names):
                    try:
                        self.client.run(
                            "MATCH (ac:AttackCampaign {name: $acname}) "
                            "MATCH (mc:Campaign {mitre_id: $mid}) "
                            "MERGE (ac)-[r:CROSS_REF]->(mc) "
                            "SET r.confidence=0.90, r.source='MODULE3_BRIDGE', r.created_at=$now",
                            {"acname": rc["name"], "mid": mc["mid"], "now": _NOW},
                        )
                        count += 1
                    except Exception:
                        pass
        print(f"  [M3] Created {count} CROSS_REF campaign edges")
        return count

    # ── Full run ──────────────────────────────────────────────────────────────

    def run_all(self) -> dict:
        print("\n[M3] === Bridge Building ===")
        results = {
            "vulnerability_technique": self.build_vulnerability_technique_bridges(),
            "observed_using_propagation": self.propagate_uses_via_same_as(),
            "attack_chain": self.build_attack_chain_edges(),
            "indicator_cve": self.link_indicators_to_cves(),
            "campaign_crossref": self.cross_reference_campaigns(),
        }
        total = sum(results.values())
        print(f"[M3] Bridge building complete: {total} total bridge edges created")
        return results

"""
Module 2 - CTI Graph Neo4j Importer
=====================================
Imports a CTIDocumentGraph into Neo4j.

Node labels used:
  ThreatActor, IntrusionSet, AttackCampaign, Tool, Malware, Vulnerability,
  Target (for TOB), Indicator, AttackStep

All nodes carry: source='REPORT_NLP', source_doc=doc_id, confidence, imported_at

Bridge edges to MITRE (Module 3 will create SAME_AS / MAPS_TO edges):
  This importer only creates within-report edges.
  It also stores mitre_technique_id on nodes so Module 3 can link them.
"""

from datetime import datetime, timezone
from src.graph.neo4j_client import Neo4jClient
from src.module2_report.cti_models import CTIDocumentGraph

_NOW = datetime.now(timezone.utc).isoformat()
_SRC = "REPORT_NLP"


class CTIGraphImporter:

    def __init__(self, client: Neo4jClient):
        self.client = client

    def import_document(self, graph: CTIDocumentGraph):
        doc_id = graph.doc_id
        print(f"\n[M2] Importing CTI graph for: {doc_id}")
        node_count = 0
        edge_count = 0

        # ── Threat Actors ─────────────────────────────────────────────────────
        for ta in graph.threat_actors:
            self.client.run(
                "MERGE (n:ThreatActor {name: $name}) "
                "SET n.source=$src, n.source_doc=$doc, n.confidence=$conf, "
                "n.aliases=$aliases, n.aliases_text=$at, "
                "n.nation_state=$ns, n.motivation=$mot, "
                "n.sophistication=$soph, n.evidence=$ev, n.imported_at=$now",
                {
                    "name": ta.name, "src": _SRC, "doc": doc_id,
                    "conf": ta.confidence, "aliases": ta.aliases,
                    "at": " | ".join(ta.aliases),
                    "ns": ta.nation_state or "", "mot": ta.motivation,
                    "soph": ta.sophistication, "ev": ta.evidence, "now": _NOW,
                },
            )
            node_count += 1

        # ── Intrusion Sets ────────────────────────────────────────────────────
        for is_ in graph.intrusion_sets:
            self.client.run(
                "MERGE (n:IntrusionSet {name: $name}) "
                "SET n.source=$src, n.source_doc=$doc, n.confidence=$conf, "
                "n.aliases=$aliases, n.description=$desc, n.evidence=$ev, n.imported_at=$now",
                {
                    "name": is_.name, "src": _SRC, "doc": doc_id,
                    "conf": is_.confidence, "aliases": is_.aliases,
                    "desc": is_.description, "ev": is_.evidence, "now": _NOW,
                },
            )
            node_count += 1
            # TA -> IS attributed-to
            for actor_name in is_.attributed_actors:
                try:
                    self.client.run(
                        "MATCH (ta:ThreatActor {name: $ta_name}) "
                        "MATCH (is_:IntrusionSet {name: $is_name}) "
                        "MERGE (ta)-[r:ATTRIBUTED_TO]->(is_) "
                        "SET r.source=$src, r.source_doc=$doc, r.confidence=$conf",
                        {
                            "ta_name": actor_name, "is_name": is_.name,
                            "src": _SRC, "doc": doc_id, "conf": is_.confidence,
                        },
                    )
                    edge_count += 1
                except Exception:
                    pass

        # ── Attack Campaigns ──────────────────────────────────────────────────
        for ac in graph.attack_campaigns:
            self.client.run(
                "MERGE (n:AttackCampaign {name: $name}) "
                "SET n.source=$src, n.source_doc=$doc, n.confidence=$conf, "
                "n.description=$desc, n.start_date=$start, n.end_date=$end, "
                "n.objective=$obj, n.evidence=$ev, n.imported_at=$now",
                {
                    "name": ac.name, "src": _SRC, "doc": doc_id,
                    "conf": ac.confidence, "desc": ac.description,
                    "start": ac.start_date or "", "end": ac.end_date or "",
                    "obj": ac.objective, "ev": ac.evidence, "now": _NOW,
                },
            )
            node_count += 1

        # ── Tools ─────────────────────────────────────────────────────────────
        for tool in graph.tools:
            self.client.run(
                "MERGE (n:Tool {name: $name}) "
                "SET n.source=$src, n.source_doc=$doc, n.confidence=$conf, "
                "n.tool_type=$ttype, n.aliases=$aliases, n.description=$desc, "
                "n.mitre_software_id=$sid, n.evidence=$ev, n.imported_at=$now",
                {
                    "name": tool.name, "src": _SRC, "doc": doc_id,
                    "conf": tool.confidence, "ttype": tool.tool_type,
                    "aliases": tool.aliases, "desc": tool.description,
                    "sid": tool.mitre_software_id or "", "ev": tool.evidence, "now": _NOW,
                },
            )
            node_count += 1

        # ── Malware ───────────────────────────────────────────────────────────
        for mw in graph.malware:
            self.client.run(
                "MERGE (n:Malware {name: $name}) "
                "SET n.source=$src, n.source_doc=$doc, n.confidence=$conf, "
                "n.malware_type=$mtype, n.aliases=$aliases, n.platforms=$platforms, "
                "n.description=$desc, n.mitre_software_id=$sid, "
                "n.evidence=$ev, n.imported_at=$now",
                {
                    "name": mw.name, "src": _SRC, "doc": doc_id,
                    "conf": mw.confidence, "mtype": mw.malware_type,
                    "aliases": mw.aliases, "platforms": mw.platforms,
                    "desc": mw.description, "sid": mw.mitre_software_id or "",
                    "ev": mw.evidence, "now": _NOW,
                },
            )
            node_count += 1

        # ── Vulnerabilities ───────────────────────────────────────────────────
        for vul in graph.vulnerabilities:
            node_name = vul.cve_id or vul.name
            self.client.run(
                "MERGE (n:Vulnerability {name: $name}) "
                "SET n.source=$src, n.source_doc=$doc, n.confidence=$conf, "
                "n.cve_id=$cve, n.cwe_id=$cwe, n.description=$desc, "
                "n.cvss_score=$cvss, n.affected_products=$prods, "
                "n.mitre_technique_id=$tid, n.evidence=$ev, n.imported_at=$now",
                {
                    "name": node_name, "src": _SRC, "doc": doc_id,
                    "conf": vul.confidence, "cve": vul.cve_id or "",
                    "cwe": vul.cwe_id or "", "desc": vul.description,
                    "cvss": vul.cvss_score or 0.0,
                    "prods": vul.affected_products,
                    "tid": vul.mitre_technique_id or "", "ev": vul.evidence, "now": _NOW,
                },
            )
            node_count += 1

        # ── Threat Objects (Targets) ──────────────────────────────────────────
        for tob in graph.threat_objects:
            self.client.run(
                "MERGE (n:Target {name: $name}) "
                "SET n.source=$src, n.source_doc=$doc, n.confidence=$conf, "
                "n.object_type=$otype, n.sector=$sector, n.country=$country, "
                "n.domain=$domain, n.ip=$ip, n.criticality=$crit, "
                "n.evidence=$ev, n.imported_at=$now",
                {
                    "name": tob.name, "src": _SRC, "doc": doc_id,
                    "conf": tob.confidence, "otype": tob.object_type,
                    "sector": tob.sector, "country": tob.country,
                    "domain": tob.domain or "", "ip": tob.ip or "",
                    "crit": tob.criticality, "ev": tob.evidence, "now": _NOW,
                },
            )
            node_count += 1

        # ── Indicators ───────────────────────────────────────────────────────
        for ioc in graph.indicators:
            self.client.run(
                "MERGE (n:Indicator {value: $value}) "
                "SET n.type=$type, n.context=$ctx, n.confidence=$conf, "
                "n.associated_malware=$mw, n.associated_technique=$tid, "
                "n.source=$src, n.source_doc=$doc, n.imported_at=$now",
                {
                    "value": ioc.value, "type": ioc.type, "ctx": ioc.context,
                    "conf": ioc.confidence, "mw": ioc.associated_malware,
                    "tid": ioc.associated_technique or "",
                    "src": _SRC, "doc": doc_id, "now": _NOW,
                },
            )
            node_count += 1
            # Link indicator -> malware
            for mw_name in ioc.associated_malware:
                try:
                    self.client.run(
                        "MATCH (ioc:Indicator {value: $val}) "
                        "MATCH (mw:Malware {name: $mw}) "
                        "MERGE (ioc)-[r:ASSOCIATED_WITH]->(mw) "
                        "SET r.source=$src, r.source_doc=$doc",
                        {"val": ioc.value, "mw": mw_name, "src": _SRC, "doc": doc_id},
                    )
                    edge_count += 1
                except Exception:
                    pass

        # ── Relationships (full CtiErRe 20 types) ────────────────────────────
        rel_type_map = {
            "USES":             "USES",
            "TARGETS":          "TARGETS",
            "CONDUCTED":        "CONDUCTED",
            "DEPLOYED":         "DEPLOYED",
            "ATTRIBUTED_TO":    "ATTRIBUTED_TO",
            "SAME_AS":          "SAME_AS",
            "EXPLOITS":         "EXPLOITS",
            "ASSOCIATED_WITH":  "ASSOCIATED_WITH",
        }
        label_map = {
            "TA":       "ThreatActor",
            "IS":       "IntrusionSet",
            "AC":       "AttackCampaign",
            "TO":       "Tool",
            "MW":       "Malware",
            "VUL":      "Vulnerability",
            "TOB":      "Target",
            "Indicator": "Indicator",
            # fallback: any label
        }

        for rel in graph.relationships:
            neo4j_type = rel_type_map.get(rel.relationship.upper(), "ASSOCIATED_WITH")
            src_label = label_map.get(rel.source_type, rel.source_type)
            tgt_label = label_map.get(rel.target_type, rel.target_type)
            try:
                self.client.run(
                    f"MATCH (src:{src_label}) WHERE src.name = $sname OR src.value = $sname "
                    f"MATCH (tgt:{tgt_label}) WHERE tgt.name = $tname OR tgt.value = $tname "
                    f"MERGE (src)-[r:{neo4j_type}]->(tgt) "
                    f"SET r.source=$src_tag, r.source_doc=$doc, "
                    f"r.confidence=$conf, r.evidence_text=$ev",
                    {
                        "sname": rel.source_name, "tname": rel.target_name,
                        "src_tag": _SRC, "doc": doc_id,
                        "conf": rel.confidence, "ev": rel.evidence_text,
                    },
                )
                edge_count += 1
            except Exception:
                pass

        print(f"[M2] Imported {node_count} nodes, {edge_count} edges for doc {doc_id}")

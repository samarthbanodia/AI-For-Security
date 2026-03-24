# CTI Knowledge Graph Pipeline — 5 Module Architecture

## Overview

Production-level cyber threat intelligence (CTI) knowledge graph system
combining MITRE ATT&CK, threat report NLP extraction, graph fusion, GraphRAG,
GNN retrieval, and comprehensive evaluation.

---

## Module Architecture

```
Module 1: MITRE ATT&CK Graph
  src/module1_mitre/
  ├── schema.py           — Full ontology: 14 node types, all edge types
  ├── extended_parser.py  — STIX parser + CVE/CWE/CAPEC/DataSource/DataComponent
  ├── neo4j_setup.py      — Constraints, B-tree indexes, fulltext indexes
  ├── importer.py         — Neo4j importer (idempotent MERGE)
  └── pipeline.py         — M1 entry point

Module 2: Threat Report Graph
  src/module2_report/
  ├── cti_models.py       — CtiErRe schema: 7 entities, 20 relationship types
  ├── cti_extractor.py    — GPT-4o NER+RE with full CTI schema prompts
  ├── graph_builder.py    — Chunk aggregation + entity deduplication
  ├── neo4j_importer.py   — Neo4j import with confidence tracking
  └── pipeline.py         — M2 entry point (auto-discover or specific files)

Module 3: Graph Fusion & Mapping
  src/module3_mapping/
  ├── entity_resolver.py  — SAME_AS: exact > alias > fuzzy (88%) > embedding (0.85)
  ├── ttp_aligner.py      — MAPS_TO: ID match > BGE-M3 semantic (0.68 threshold)
  ├── bridge_builder.py   — 5 bridge edge types across both graphs
  └── pipeline.py         — M3 entry point (runs all 3 steps in sequence)

Module 4a: GraphRAG Pipeline
  src/module4_retrieval/graphrag/
  ├── community_detector.py   — Louvain on exported networkx graph
  ├── community_summarizer.py — GPT-4o community reports + global context
  ├── graphrag_retriever.py   — Local (k-hop) + Global (community) + Hybrid
  └── pipeline.py             — GraphRAGPipelineV2 (extends existing stack)

Module 4b: GNN Pipeline
  src/module4_retrieval/gnn/
  ├── model.py            — DualGraphGNN: 2-layer GCN + attention + LayerNorm
  ├── graph_loader.py     — Neo4j → PyTorch tensors with edge-type weights
  ├── trainer.py          — Self-supervised link prediction training
  ├── retriever.py        — α·attention + (1-α)·cosine scoring
  └── pipeline.py         — GNNPipeline (standalone retrieve + generate)

Module 5: Evaluation
  src/module5_eval/
  ├── eval_dataset.py     — 15 queries across FACTUAL/REASONING/ANALYTICAL
  ├── mine1.py            — KG completion: MRR, Hits@1/5/10
  ├── mine2.py            — Retrieval: P@K, R@K, NDCG@K, MAP, MRR
  ├── llm_judge.py        — GPT-4o judge: 5-dim scoring + head-to-head
  └── runner.py           — Full evaluation orchestrator
```

---

## Key Design Decisions

### Module 3 — Why it's the most important
Module 3 creates the unified knowledge graph that makes everything else work:
- **SAME_AS** edges: Report entities ↔ MITRE canonical nodes
  - Multi-stage: exact → alias → fuzzy (rapidfuzz 88%) → embedding (BGE-M3 0.85)
- **MAPS_TO** edges: Attack descriptions / vulnerabilities → MITRE techniques
  - ID-first, then BGE-M3 semantic similarity (0.68 threshold)
- **EXPLOITS_TECHNIQUE**: Vulnerability → Technique (direct path)
- **OBSERVED_USING**: Propagated from SAME_AS (if report actor = MITRE actor, copy USES edges)
- **ATTACK_CHAIN**: TA → Campaign → Software → Technique (multi-hop derived path)

This enables queries like:
- "What techniques are linked to CVE-X?" → Vulnerability → EXPLOITS_TECHNIQUE → Technique
- "What did APT36 do in Pahalgam?" → report TA -SAME_AS→ MITRE TA + CONDUCTED → AttackCampaign
- "How to defend against this campaign?" → OBSERVED_USING → Technique → MITIGATES → Mitigation

### Module 4 — Two separate pipelines
**GraphRAG**: Best for complex, multi-entity questions requiring community-level context
  - Communities capture natural clusters (tactic-aligned, actor-aligned, campaign-aligned)
  - Global mode: "What are the major threat clusters in this graph?"
  - Local mode: "What does the 2-hop neighborhood of APT36 look like?"

**GNN**: Best for structural/similarity-based queries
  - Learns node representations that encode graph topology + semantics
  - Attention weights identify structurally important nodes (hubs)
  - Better at "find nodes similar to X" queries

### Module 5 — Three-tier evaluation
**MINE1** (graph quality): Does the KG actually encode the right knowledge?
  - Tests: MITRE USES link prediction, MAPS_TO accuracy, SAME_AS precision
**MINE2** (retrieval quality): Do retrieved results match ground truth?
  - Compares GraphRAG vs GNN vs Baseline on P@K, NDCG, MAP, MRR
**LLM Judge** (answer quality): Are generated answers accurate and useful?
  - 5-dim scoring: Relevance, Faithfulness, Completeness, Accuracy, Usefulness
  - Head-to-head: GraphRAG vs GNN on 15 queries across 3 difficulty tiers

---

## Quick Start

```bash
cd graphrag-cyber

# Install
pip install -r requirements.txt

# Setup .env
cp .env.example .env  # fill in API keys

# Run full pipeline
python run_pipeline.py --module all --reports-dir data/reports/

# Run specific modules
python run_pipeline.py --module 1                          # MITRE graph only
python run_pipeline.py --module 2 --report-files data/reports/pahalgam_report.txt
python run_pipeline.py --module 3                          # fusion + mapping
python run_pipeline.py --module 4 --graphrag-setup --gnn-train  # both retrieval pipelines
python run_pipeline.py --module 5 --eval-judge             # LLM evaluation only

# Query
python run_pipeline.py --query "What techniques does APT36 use?" --pipeline-type graphrag
python run_pipeline.py --query "Explain the Pahalgam attack chain" --pipeline-type gnn
```

---

## Graph Schema Summary

### Node Labels (16 types)
| Label | Source | Key Property |
|-------|--------|--------------|
| Tactic | M1 | mitre_id (TA00XX) |
| Technique | M1 | mitre_id (T1XXX) |
| ThreatActor | M1+M2 | mitre_id / name |
| Malware | M1+M2 | mitre_id / name |
| Tool | M1+M2 | mitre_id / name |
| Mitigation | M1 | mitre_id (M1XXX) |
| Campaign | M1 | mitre_id (C00XX) |
| DataSource | M1 | mitre_id (DS00XX) |
| DataComponent | M1 | mitre_id |
| CAPEC | M1 | capec_id (CAPEC-NNN) |
| CVE | M1 | cve_id (CVE-YYYY-NNNN) |
| Platform | M1 | name |
| IntrusionSet | M2 | name |
| AttackCampaign | M2 | name |
| Target | M2 | name |
| Indicator | M2 | value |
| CommunityReport | M4 | community_id |

### Key Edge Types
| Edge | Source → Target | Module |
|------|-----------------|--------|
| BELONGS_TO | Technique → Tactic | M1 |
| USES | Actor/Malware → Technique | M1 |
| MITIGATES | Mitigation → Technique | M1 |
| ATTRIBUTED_TO | Campaign → Actor | M1 |
| PATTERNS | CAPEC → Technique | M1 |
| CONDUCTED | ThreatActor → AttackCampaign | M2 |
| MAPS_TO | Vulnerability → Technique | M3 |
| SAME_AS | ReportNode → MITRENode | M3 |
| OBSERVED_USING | ThreatActor → Technique | M3 |
| ATTACK_CHAIN | ThreatActor → Technique | M3 |
| EXPLOITS_TECHNIQUE | Vulnerability → Technique | M3 |

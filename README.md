# graphrag-cyber

**A 5-module Cyber Threat Intelligence Knowledge Graph pipeline** that ingests MITRE ATT&CK and unstructured threat reports, fuses them into a single Neo4j graph, and enables retrieval-augmented generation (RAG) via both GraphRAG and Graph Neural Network (GNN) pathways.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Pipeline Flow Map](#pipeline-flow-map)
3. [Prerequisites & Installation](#prerequisites--installation)
4. [Environment Setup](#environment-setup)
5. [Running the Pipeline](#running-the-pipeline)
6. [Module Reference](#module-reference)
   - [Module 1 — MITRE ATT&CK Graph](#module-1--mitre-attck-graph)
   - [Module 2 — Threat Report Graph](#module-2--threat-report-graph)
   - [Module 3 — Graph Fusion](#module-3--graph-fusion)
   - [Module 4a — GraphRAG Retrieval](#module-4a--graphrag-retrieval)
   - [Module 4b — GNN Retrieval](#module-4b--gnn-retrieval)
   - [Module 5 — Evaluation](#module-5--evaluation)
7. [Knowledge Graph Schema](#knowledge-graph-schema)
   - [MITRE Node Types (14)](#mitre-node-types-14)
   - [Report Node Types (7)](#report-node-types-7)
   - [All Edge Types](#all-edge-types)
8. [GPT-4o Extraction Prompts](#gpt-4o-extraction-prompts)
9. [Evaluation Queries](#evaluation-queries)
10. [File Tree](#file-tree)
11. [Troubleshooting](#troubleshooting)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        graphrag-cyber                               │
│                                                                     │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐                        │
│  │  M1      │   │  M2      │   │  M3      │                        │
│  │  MITRE   │   │  Report  │   │  Graph   │                        │
│  │  ATT&CK  │──▶│  Graph   │──▶│  Fusion  │                        │
│  │  Graph   │   │  (NLP)   │   │          │                        │
│  └──────────┘   └──────────┘   └────┬─────┘                        │
│                                      │  Single fused Neo4j graph    │
│                               ┌──────▼──────┐                       │
│                               │    Neo4j    │                       │
│                               │  bolt:7687  │                       │
│                               └──────┬──────┘                       │
│                         ┌────────────┴────────────┐                 │
│                    ┌────▼────┐              ┌─────▼────┐            │
│                    │  M4a    │              │  M4b     │            │
│                    │ GraphRAG│              │  GNN     │            │
│                    │Retrieval│              │ Retrieval│            │
│                    └────┬────┘              └─────┬────┘            │
│                         └───────────┬─────────────┘                 │
│                               ┌─────▼──────┐                        │
│                               │    M5      │                        │
│                               │ Evaluation │                        │
│                               └────────────┘                        │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Pipeline Flow Map

```
INPUT: MITRE enterprise-attack.json + PDF/TXT threat reports
           │
           ▼
┌──────────────────────────────────────────────────────────────────────┐
│  MODULE 1 — MITRE ATT&CK Graph                                       │
│                                                                      │
│  enterprise-attack.json (STIX 2.1)                                   │
│       │                                                              │
│       ├─ extended_parser.py ─▶ 14 node types extracted              │
│       │    Tactic, Technique, ThreatActor, Malware, Tool,           │
│       │    Mitigation, Campaign, DataSource, DataComponent,          │
│       │    CAPEC, CVE, CWE, Platform                                 │
│       │                                                              │
│       └─ importer.py ──────▶ MERGE into Neo4j (idempotent)          │
│            neo4j_setup.py   Creates constraints + fulltext indexes   │
└──────────────────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────────────────┐
│  MODULE 2 — Threat Report Graph                                      │
│                                                                      │
│  PDF/TXT reports                                                     │
│       │                                                              │
│       ├─ doc_loader.py ─────▶ load text (PDF/TXT/DOCX)              │
│       ├─ chunker.py ─────────▶ 500-char chunks, 80-char overlap     │
│       │                                                              │
│       └─ cti_extractor.py ──▶ GPT-4o TWO-PASS extraction           │
│            PASS 1: Entity extraction (7 types + IoC + timeline)     │
│                 → CTIChunkResult (JSON, temperature=0.05)            │
│            PASS 2: Relationship extraction (20 rel types)            │
│                 → list[CTIRelationship]                              │
│                                                                      │
│       ├─ graph_builder.py ──▶ Entity deduplication across chunks    │
│       └─ neo4j_importer.py ─▶ MERGE into Neo4j with confidence      │
└──────────────────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────────────────┐
│  MODULE 3 — Graph Fusion (CRITICAL — connects M1 and M2)            │
│                                                                      │
│  entity_resolver.py                                                  │
│       Exact ──▶ Alias ──▶ Fuzzy (RapidFuzz ≥88) ──▶ Embed (≥0.85) │
│       Creates: SAME_AS edges  (report TA ↔ MITRE ThreatActor)       │
│                                                                      │
│  ttp_aligner.py                                                      │
│       ID match ──▶ BGE-M3 semantic similarity (≥0.68)               │
│       Creates: MAPS_TO edges  (report Malware ↔ MITRE Technique)    │
│                                                                      │
│  bridge_builder.py                                                   │
│       EXPLOITS_TECHNIQUE  : Vulnerability ──▶ Technique             │
│       OBSERVED_USING      : ThreatActor ──▶ Technique (propagated)  │
│       ATTACK_CHAIN        : ThreatActor ──▶ Technique (derived)     │
│       LINKED_TO_CVE       : Indicator ──▶ CVE                       │
│       CROSS_REF           : AttackCampaign ──▶ Campaign (MITRE)     │
└──────────────────────────────────────────────────────────────────────┘
           │
           ▼  (Single fused Neo4j graph: M1 + M2 + M3 bridge edges)
           │
     ┌─────┴─────┐
     │           │
     ▼           ▼
┌─────────┐  ┌────────────────────────────────────────────────────────┐
│ MODULE  │  │ MODULE 4b — GNN Retrieval                              │
│ 4a      │  │                                                        │
│ GraphRAG│  │  graph_loader.py                                       │
│         │  │    Neo4j ──▶ node features (BGE-M3 1024-dim)           │
│ Louvain │  │           ──▶ edge_index (COO) + edge_weights           │
│ commun- │  │                                                        │
│ ities   │  │  trainer.py                                             │
│         │  │    DualGraphGNN: FC(1024→256)→MP→LN→FC(256→128)→LN    │
│ GPT-4o  │  │    Link prediction training (BCE, Adam, 30 epochs)     │
│ summari-│  │    Saves: gnn_model.pt + gnn_embeddings.npy +          │
│ zation  │  │           gnn_attentions.npy + gnn_metadata.json       │
│         │  │                                                        │
│ local + │  │  retriever.py                                          │
│ global +│  │    score = 0.45×attn + 0.55×cosine_sim(128-dim)        │
│ hybrid  │  │    + 0.15 seed boost (T-ID/CVE in query)               │
│ retriev.│  │    + 0.08 report boost (REPORT_NLP source nodes)       │
└────┬────┘  └────────────────────┬───────────────────────────────────┘
     └───────────────┬────────────┘
                     ▼
             GPT-4o answer generation
             ConfidenceScorer → AuditLogger
                     │
                     ▼
┌──────────────────────────────────────────────────────────────────────┐
│  MODULE 5 — Evaluation                                               │
│                                                                      │
│  MINE1: KG Completion    — MRR, Hits@1/5/10 on USES/MAPS_TO/SAME_AS │
│  MINE2: Retrieval        — P@K, R@K, NDCG@K, MAP, MRR               │
│  LLM Judge: GPT-4o       — 5-dim scoring on 15 hardcoded queries    │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Prerequisites & Installation

### System Requirements
- Python 3.12+
- Docker Desktop (for Neo4j)
- 8 GB RAM minimum (16 GB recommended for GNN training)
- GPU optional (CPU training supported)

### Install Dependencies

```bash
cd graphrag-cyber
pip install -r requirements.txt
```

Key packages:
| Package | Purpose |
|---------|---------|
| `mitreattack-python` | Parse MITRE ATT&CK STIX bundles |
| `stix2` | STIX 2.1 object handling |
| `openai` | GPT-4o extraction + answer generation |
| `neo4j` | Neo4j Bolt driver |
| `pinecone` | Vector store (dense + sparse) |
| `torch` | GNN training |
| `FlagEmbedding` | BGE-M3 embeddings (GNN node features) |
| `rapidfuzz` | Fuzzy entity matching (Module 3) |
| `networkx` | Louvain community detection |
| `pdfminer.six` | PDF text extraction |
| `pydantic` | Data model validation |

### Start Neo4j

```bash
# First time — create container:
docker run -d \
  --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/graphrag123 \
  -e NEO4J_PLUGINS='["apoc"]' \
  neo4j:5.18

# Subsequent runs — start existing container:
docker start neo4j
```

Browser UI: http://localhost:7474 (user: `neo4j`, password: `graphrag123`)

---

## Environment Setup

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

```env
# OpenAI (required for M2 extraction, M4 generation, M5 judge)
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-2024-11-20
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

# Pinecone (required for GraphRAG hybrid retrieval)
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=graphrag-cyber
PINECONE_ENVIRONMENT=us-east-1

# Neo4j (must match Docker -e NEO4J_AUTH)
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=graphrag123      # NOT "neo4j" — Neo4j 5+ rejects it

# MITRE data path
MITRE_STIX_PATH=./data/mitre/enterprise-attack.json
MITRE_VERSION=v16.1

# Pipeline tuning
CHUNK_SIZE=500
CHUNK_OVERLAP=80
RETRIEVAL_TOP_K=80
RERANK_TOP_K=10
CONFIDENCE_THRESHOLD=0.35
BGE_MODEL_NAME=BAAI/bge-m3

# Audit log
AUDIT_LOG_PATH=./data/audit.jsonl
```

### Download MITRE ATT&CK Data

```bash
# Option 1 — script:
bash scripts/download_mitre.sh

# Option 2 — manual download:
# Download enterprise-attack.json from https://github.com/mitre/cti
# Save to: data/mitre/enterprise-attack.json
```

---

## Running the Pipeline

### Full Pipeline (All Modules)

```bash
python run_pipeline.py --module all --reports-dir data/reports/
```

### Step-by-Step (Recommended for First Run)

```bash
# Step 1: Build MITRE ATT&CK graph
python run_pipeline.py --module 1

# Step 2: Extract threat reports (PDF or TXT)
python run_pipeline.py --module 2 --reports-dir data/reports/
# Or specific files:
python run_pipeline.py --module 2 --report-files data/reports/pahalgam_report.txt

# Step 3: Fuse the two graphs
python run_pipeline.py --module 3

# Step 4a: Setup GraphRAG (community detection + summarization)
python run_pipeline.py --module 4 --graphrag-setup

# Step 4b: Train GNN
python run_pipeline.py --module 4 --gnn-train

# Step 5: Run evaluation
python run_pipeline.py --module 5 --eval-mine1 --eval-mine2 --eval-judge
```

### Query the System

```bash
# GraphRAG query
python run_pipeline.py --query "What techniques does APT36 use?" --pipeline-type graphrag

# GNN query
python run_pipeline.py --query "What malware does SideCopy deploy?" --pipeline-type gnn
```

### Standalone Scripts

| Script | Purpose |
|--------|---------|
| `run_gnn.py` | GNN train / query |
| `run_gnn_eval.py` | GNN-only MINE2 + LLM judge evaluation |
| `run_eval.py` | Full evaluation (GraphRAG vs GNN vs Baseline) |
| `run_graphrag.py` | GraphRAG standalone queries |

```bash
# GNN standalone
python run_gnn.py --train
python run_gnn.py --query "What techniques does Lazarus use?"
python run_gnn.py --info    # show model stats + node distribution

# GNN evaluation only
python run_gnn_eval.py --eval-all --output data/eval/gnn_eval.json
python run_gnn_eval.py --eval-mine2 --tiers FACTUAL REASONING
python run_gnn_eval.py --eval-judge --tiers ANALYTICAL
python run_gnn_eval.py --print-results data/eval/gnn_eval.json

# Full evaluation
python run_eval.py --all
python run_eval.py --mine2 --judge --tiers FACTUAL
python run_eval.py --print-results data/eval/results.json
```

### CLI Flags Reference

```
run_pipeline.py:
  --module {1|2|3|4|5|all}
  --module4-mode {graphrag|gnn|both}
  --report-files FILE [...]
  --reports-dir DIR
  --graphrag-setup            community detection + GPT-4o summarization
  --gnn-train                 train GNN
  --gnn-retrain               force retrain
  --force-reimport            re-run M1/M2/M3 even if already done
  --eval-mine1/mine2/judge
  --eval-tiers {FACTUAL|REASONING|ANALYTICAL}
  --query QUERY
  --pipeline-type {graphrag|gnn}
  --save-eval PATH

run_gnn_eval.py:
  --eval-all / --eval-mine2 / --eval-judge
  --tiers FACTUAL REASONING ANALYTICAL
  --top-k N               nodes retrieved per query (default 20)
  --train / --force-retrain
  --query "..."           single-query sanity check
  --output PATH           save JSON results
  --print-results PATH    pretty-print saved results
```

---

## Module Reference

### Module 1 — MITRE ATT&CK Graph

**Location:** `src/module1_mitre/`

| File | Role |
|------|------|
| `schema.py` | Pydantic models for all 14 node types |
| `extended_parser.py` | Parses STIX 2.1 JSON + CVE/CWE/CAPEC extensions |
| `neo4j_setup.py` | Creates Neo4j constraints, indexes, fulltext search |
| `importer.py` | Idempotent MERGE import into Neo4j |
| `pipeline.py` | Entry point: `MitreGraphPipeline().run()` |

**What gets imported:**
- ~700+ Techniques + Sub-techniques
- 14 Tactics
- 130+ ThreatActor groups
- 700+ Malware samples
- 80+ Tools
- 400+ Mitigations
- All CVE/CWE/CAPEC mappings

**Source:** `data/mitre/enterprise-attack.json` (STIX 2.1 bundle, ~200MB)

---

### Module 2 — Threat Report Graph

**Location:** `src/module2_report/`

| File | Role |
|------|------|
| `cti_models.py` | Pydantic models: 7 entity types + IoC + relationship |
| `cti_extractor.py` | GPT-4o two-pass NER + relationship extraction |
| `graph_builder.py` | Deduplicates entities across chunks, builds document graph |
| `neo4j_importer.py` | Imports with confidence tracking + source provenance |
| `pipeline.py` | Entry point: `ReportGraphPipeline().run(file_paths)` |

**Supported input formats:** `.pdf`, `.txt`

**Chunking:** 500-char windows, 80-char overlap (configurable in `.env`)

---

### Module 3 — Graph Fusion

**Location:** `src/module3_mapping/`

| File | Role |
|------|------|
| `entity_resolver.py` | Creates SAME_AS edges (4-stage matching) |
| `ttp_aligner.py` | Creates MAPS_TO edges (ID + semantic) |
| `bridge_builder.py` | Creates 5 derived bridge edge types |
| `pipeline.py` | Entry point: `MappingPipeline().run()` |

**Why this module is critical:**
Without M3, the MITRE graph and report graph are completely disconnected. M3 stitches them so retrieval can traverse both (e.g., report actor → SAME_AS → MITRE actor → USES → MITRE technique → MITIGATES → Mitigation).

---

### Module 4a — GraphRAG Retrieval

**Location:** `src/module4_retrieval/graphrag/`

| File | Role |
|------|------|
| `community_detector.py` | Louvain clustering via networkx on exported Neo4j graph |
| `community_summarizer.py` | GPT-4o generates natural-language summaries per community |
| `graphrag_retriever.py` | Local (k-hop subgraph) + Global (community semantic search) + Hybrid |
| `pipeline.py` | `GraphRAGPipelineV2` — extends existing sparse+dense+graph stack |

**Query modes:**
- **Local:** expand k-hop neighborhood around matched entities
- **Global:** embed query → search community report summaries (Pinecone)
- **Hybrid:** combine both with RRF fusion

---

### Module 4b — GNN Retrieval

**Location:** `src/module4_retrieval/gnn/`

| File | Role |
|------|------|
| `model.py` | `DualGraphGNN`: 2-layer GCN + edge-type weights + attention |
| `graph_loader.py` | Exports Neo4j → PyTorch tensors (50k node limit) |
| `trainer.py` | Self-supervised link prediction; saves `.pt` + `.npy` artifacts |
| `retriever.py` | Scores nodes by attention + cosine similarity |
| `pipeline.py` | `GNNPipeline`: train → retrieve → generate |

**GNN Architecture:**
```
Input: node features (BGE-M3, 1024-dim) + edge_index (COO) + edge_weights

Layer 1:  FC(1024 → 256) + ReLU + Dropout(0.2)
          2-round weighted message passing: h_v ← 0.7·h_v + 0.3·Σ(w_uv·h_u / deg)
          LayerNorm(256)

Layer 2:  FC(256 → 128) + ReLU
          2-round weighted message passing
          LayerNorm(128)

Attention: FC(128 → 64) + ReLU + FC(64 → 1) + Sigmoid → α_v ∈ (0,1) per node

Output:   128-dim embeddings per node + attention weights (saved to disk)
```

**Edge type weights for message passing:**

| Edge Type | Weight |
|-----------|--------|
| USES, MITIGATES | 1.00 |
| EXPLOITS_TECHNIQUE, ATTRIBUTED_TO | 0.85 |
| SAME_AS, MAPS_TO, OBSERVED_USING | 0.80 |
| ATTACK_CHAIN | 0.75 |
| CONDUCTED, DEPLOYED, TARGETS | 0.70 |
| BELONGS_TO, HAS_SUBTECHNIQUE | 0.60 |
| ASSOCIATED_WITH | 0.50 |

**Retrieval scoring:**
```
score(node) = 0.45 × attention_weight(node)
            + 0.55 × cosine_sim(projected_query, node_embedding)
            + 0.15 [if node's MITRE ID mentioned in query]
            + 0.08 [if node came from a threat report (REPORT_NLP)]
```

**Saved artifacts:**
```
data/gnn/
  gnn_model.pt          # trained DualGraphGNN weights
  gnn_embeddings.npy    # final node embeddings (N × 128)
  gnn_attentions.npy    # per-node attention weights (N × 1)
  gnn_metadata.json     # node_id_map, node_metadata, input_dim
```

---

### Module 5 — Evaluation

**Location:** `src/module5_eval/`

| File | Role |
|------|------|
| `eval_dataset.py` | 15 hardcoded queries with ground truth |
| `mine1.py` | KG completion: MRR, Hits@1/5/10 |
| `mine2.py` | Retrieval: P@K, R@K, NDCG@K, MAP, MRR |
| `llm_judge.py` | GPT-4o judge: 5-dim scoring + coverage + hallucination |
| `runner.py` | Orchestrates all evaluations, saves results JSON |

**LLM Judge dimensions:**

| Dimension | Weight | Description |
|-----------|--------|-------------|
| Relevance | 0.25 | Does answer address the query? |
| Faithfulness | 0.25 | Are claims grounded in retrieved context? |
| Completeness | 0.20 | Are expected TTPs/actors covered? |
| Accuracy | 0.20 | Are technique IDs, CVEs, names correct? |
| Usefulness | 0.10 | Actionable for a SOC analyst? |

Additional: Technique coverage %, Actor coverage %, Hallucination score (0–1)

---

## Knowledge Graph Schema

### MITRE Node Types (14)

| Label | MITRE ID Format | Key Properties |
|-------|----------------|----------------|
| `Tactic` | TA0001–TA0043 | name, shortname, description |
| `Technique` | T1001–T1620 | name, is_subtechnique, platforms[], tactic_ids[], detection_guidance |
| `ThreatActor` | G0001–G0146 | name, aliases[], country, motivation |
| `Malware` | S0001–S0700 | name, aliases[], platforms[], malware_types[] |
| `Tool` | S0002–S0735 | name, aliases[], platforms[] |
| `Mitigation` | M1001–M1057 | name, description |
| `Campaign` | C0001–C0040 | name, aliases[], first_seen, last_seen |
| `DataSource` | DS0001–DS0036 | name, platforms[] |
| `DataComponent` | — | name, parent_data_source |
| `CVE` | CVE-YYYY-NNNNN | cvss_score, severity, affected_products[], cwe_ids[] |
| `CWE` | CWE-NNN | name, description |
| `CAPEC` | CAPEC-NNN | name, related_techniques[] |
| `Platform` | — | name (Windows, Linux, macOS, ...) |

### Report Node Types (7)

Based on the **CtiErRe schema** (Liu et al., PeerJ CS 2025):

| Label | Code | Key Properties |
|-------|------|----------------|
| `ThreatActor` | TA | name, aliases[], nation_state, motivation, sophistication, confidence |
| `IntrusionSet` | IS | name, aliases[], attributed_actors[], confidence |
| `AttackCampaign` | AC | name, start_date, end_date, objective, confidence |
| `Tool` | TO | name, tool_type (rat\|loader\|dropper\|c2\|scanner\|lateral), mitre_software_id |
| `Malware` | MW | name, malware_type (trojan\|backdoor\|ransomware\|worm\|spyware\|dropper), platforms[] |
| `Vulnerability` | VUL | name, cve_id, cwe_id, cvss_score, mitre_technique_id |
| `ThreatObject` | TOB | name, object_type, sector, country, criticality |

Plus auxiliary types: `Indicator` (IoC), `AttackStep`, `TimelineEvent`, `ImpactMetric`

### All Edge Types

**MITRE edges (M1):**

| Edge | From → To | Meaning |
|------|-----------|---------|
| `BELONGS_TO` | Technique → Tactic | technique belongs to a tactic phase |
| `HAS_SUBTECHNIQUE` | Technique → Technique | parent/sub relationship |
| `USES` | ThreatActor/Campaign/Malware → Technique/Tool/Malware | observed usage |
| `MITIGATES` | Mitigation → Technique | defensive measure for technique |
| `ATTRIBUTED_TO` | Campaign → ThreatActor | campaign attribution |
| `DETECTS` | DataComponent → Technique | detection coverage |
| `EXPLOITS` | CVE → Technique | CVE exploits a technique |
| `PATTERNS` | CAPEC → Technique | attack pattern maps to technique |
| `WEAKENS` | CWE → CVE | weakness class leads to CVE |
| `HAS_DATASOURCE` | Technique → DataSource | technique has data source |
| `HAS_COMPONENT` | DataSource → DataComponent | data source sub-component |
| `TARGETS_PLATFORM` | Technique → Platform | technique targets an OS/platform |

**Report edges (M2):**

| Edge | From → To | Meaning |
|------|-----------|---------|
| `USES` | TA/IS/AC → Tool/Malware/VUL/TOB | observed in report |
| `TARGETS` | IS/AC/MW/TO → TOB/VUL | target or exploit |
| `CONDUCTED` | ThreatActor → AttackCampaign | actor ran this campaign |
| `DEPLOYED` | ThreatActor → Tool/Malware | actor deployed this |
| `ATTRIBUTED_TO` | ThreatActor → IntrusionSet | attribution |
| `ASSOCIATED_WITH` | Indicator → MW/TO/AC/TA | IoC association |

**Fusion/bridge edges (M3):**

| Edge | From → To | How Created |
|------|-----------|-------------|
| `SAME_AS` | Report node → MITRE node | exact/alias/fuzzy/embedding match |
| `MAPS_TO` | Report Malware/Tool → MITRE Technique | TTP alignment |
| `EXPLOITS_TECHNIQUE` | Vulnerability → Technique | via mitre_technique_id field |
| `OBSERVED_USING` | ThreatActor → Technique | propagated via SAME_AS chain |
| `ATTACK_CHAIN` | ThreatActor → Technique | derived: TA→Campaign→Malware→Technique |
| `LINKED_TO_CVE` | Vulnerability → CVE | via cve_id field |
| `CROSS_REF` | AttackCampaign → Campaign | name similarity |

**Confidence values by match method:**

| Method | Confidence |
|--------|-----------|
| Exact name match | 0.99 |
| CVE ID match | 0.99 |
| Alias match | 0.90–0.95 |
| Fuzzy (RapidFuzz token-sort-ratio ≥88) | 0.50–0.85 |
| Embedding cosine ≥0.85 (BGE-M3) | 0.77–0.85 |

---

## GPT-4o Extraction Prompts

### Pass 1 — Entity Extraction (`cti_extractor.py`)

**System prompt summary:**
```
You are an elite cybersecurity threat intelligence analyst with deep expertise
in MITRE ATT&CK, STIX 2.1, APT attribution, and CTI report analysis.

Extract ALL cyber threat intelligence entities from the text with maximum precision.
[...7 entity types defined with all properties...]

CONFIDENCE SCALE:
  0.90-1.00: Explicitly stated, unambiguous
  0.70-0.89: Strongly implied or inferred
  0.50-0.69: Moderately confident, circumstantial
  0.25-0.49: Speculative, weak signal
  0.00-0.24: Very uncertain

IMPORTANT:
  - Extract ONLY what is present in the text. Do not invent entities.
  - Prefer CVE IDs when vulnerabilities are mentioned.
  - Map techniques to MITRE ATT&CK IDs when possible.
  - Include exact quotes as evidence.
```

**Expected JSON output:**
```json
{
  "chunk_id": "abc123",
  "threat_actors": [
    {
      "name": "APT36",
      "aliases": ["Transparent Tribe", "ProjectM"],
      "nation_state": "Pakistan",
      "motivation": "espionage",
      "sophistication": "advanced",
      "confidence": 0.95,
      "evidence": "\"APT36, also tracked as Transparent Tribe...\""
    }
  ],
  "malware": [
    {
      "name": "CrimsonRAT",
      "aliases": ["CRIMSON"],
      "malware_type": "trojan",
      "platforms": ["Windows"],
      "mitre_software_id": "S0115",
      "confidence": 0.92,
      "evidence": "\"deployed CrimsonRAT to maintain persistence\""
    }
  ],
  "vulnerabilities": [...],
  "indicators": [
    {
      "type": "domain",
      "value": "update.microsofts.net",
      "context": "C2 server",
      "associated_malware": ["CrimsonRAT"],
      "confidence": 0.88
    }
  ],
  "relationships": []
}
```

**Model settings:** temperature=0.05, max_tokens=4096, response_format=json_object, retries=3

---

### Pass 2 — Relationship Extraction (`cti_extractor.py`)

**System prompt summary:**
```
You are a CTI analyst extracting directed relationships between entities.

VALID RELATIONSHIP TYPES (CtiErRe / STIX 2.1):
  TA  uses  {AC, TO, VUL, MW, TOB, IS}
  IS  uses  {AC, TO, VUL, MW}
  AC  uses  {TO, MW}
  MW  uses  {VUL}
  TO  targets  {VUL, TOB}
  IS/AC/MW  targets  {TOB}
  TA  conducted  AC
  TA  deployed  {TO, MW}
  TA  attributed_to  IS
  Indicator  associated_with  {MW, TO, AC, TA}

For each relationship: source_type, source_name, relationship,
target_type, target_name, confidence, evidence_text

Only extract relationships explicitly or strongly implied by the text.
```

**Expected JSON output:**
```json
{
  "relationships": [
    {
      "source_type": "TA",
      "source_name": "APT36",
      "relationship": "DEPLOYED",
      "target_type": "MW",
      "target_name": "CrimsonRAT",
      "confidence": 0.93,
      "evidence_text": "APT36 deployed CrimsonRAT through spear-phishing attachments"
    },
    {
      "source_type": "AC",
      "source_name": "Operation Pahalgam",
      "relationship": "TARGETS",
      "target_type": "TOB",
      "target_name": "Indian Ministry of Defence",
      "confidence": 0.89,
      "evidence_text": "targeting Indian government and military entities"
    }
  ]
}
```

**Model settings:** temperature=0.05, max_tokens=2048, response_format=json_object, retries=3

---

## Evaluation Queries

15 hardcoded queries across 3 difficulty tiers used in `src/module5_eval/eval_dataset.py`:

### FACTUAL Tier (direct lookups)

| ID | Query | Expected Techniques | Notes |
|----|-------|---------------------|-------|
| F01 | What MITRE ATT&CK techniques does APT36 (Transparent Tribe) use? | T1566, T1059, T1105, T1027, T1071 | Pakistan-attributed APT |
| F02 | What is MITRE technique T1059.001 and which actors use it? | T1059.001 | PowerShell sub-technique |
| F03 | What mitigations exist for credential dumping techniques? | T1003 | T1003 OS Credential Dumping |
| F04 | List all tactics in MITRE ATT&CK Enterprise framework. | — | Should enumerate all 14 tactics |
| F05 | What malware is associated with SideCopy APT group? | — | SideCopy APT (Pakistan) |

### REASONING Tier (multi-hop)

| ID | Query | Expected Techniques | Notes |
|----|-------|---------------------|-------|
| R01 | What is the complete attack chain used in the Pahalgam advisory? | T1566, T1059, T1027, T1071, T1041 | Multi-hop from report graph |
| R02 | Which threat actors target Indian government infrastructure and what techniques do they share? | T1566, T1059, T1071 | Cross-actor graph traversal |
| R03 | What CVEs were exploited in the Pahalgam campaign and which MITRE techniques do they map to? | T1190, T1203 | CVE→Technique cross-graph |
| R04 | How should a SOC team prioritize defenses against Pakistan-attributed APTs? | T1566, T1059, T1071, T1027 | Actor→Technique→Mitigation path |
| R05 | What data sources should be monitored to detect APT36 activity? | T1566, T1059, T1071 | Technique→DataSource mapping |

### ANALYTICAL Tier (complex analysis)

| ID | Query | Expected Techniques | Notes |
|----|-------|---------------------|-------|
| A01 | Provide a comprehensive threat profile for the Pahalgam cyber attack. | T1566, T1059, T1027, T1071, T1041, T1082 | Full TI report generation |
| A02 | Compare APT36 versus APT41 attack techniques. | T1566, T1059, T1071 | Cross-actor comparison |
| A03 | What is the likely next phase of the Pahalgam campaign? | T1486, T1048, T1041, T1070 | Predictive kill-chain analysis |
| A04 | Which T1059 sub-techniques are most used by nation-state APTs? | T1059.001, .003, .005, .006 | Sub-technique aggregation |
| A05 | Analyze Pakistani hacktivist groups: techniques and targets. | T1498, T1499, T1190 | Hacktivist analysis from reports |

---

## File Tree

```
graphrag-cyber/
├── .env                          # API keys (git-ignored)
├── .env.example                  # Template
├── requirements.txt
├── PIPELINE.md                   # Detailed architecture docs
├── README.md                     # This file
│
├── run_pipeline.py               # MAIN ORCHESTRATOR — all 5 modules
├── run_gnn.py                    # GNN train / query standalone
├── run_gnn_eval.py               # GNN-only MINE2 + LLM judge evaluation
├── run_graphrag.py               # GraphRAG standalone
├── run_eval.py                   # Full evaluation runner
│
├── data/
│   ├── mitre/
│   │   └── enterprise-attack.json    # MITRE ATT&CK STIX bundle (~200MB)
│   ├── reports/                      # Input threat reports (PDF/TXT)
│   │   └── pahalgam_report.txt
│   ├── processed/                    # M2 intermediate outputs
│   │   ├── chunks_*.json
│   │   ├── report_*.json
│   │   └── cti_graphs/
│   ├── gnn/                          # GNN training artifacts
│   │   ├── gnn_model.pt
│   │   ├── gnn_embeddings.npy        # N × 128
│   │   ├── gnn_attentions.npy        # N × 1
│   │   └── gnn_metadata.json
│   ├── eval/
│   │   └── results.json
│   ├── bm25_params.json              # BM25 fitted parameters
│   └── audit.jsonl                   # Pipeline audit log
│
├── scripts/
│   ├── download_mitre.sh
│   └── setup_env.sh
│
└── src/
    ├── config.py                     # Pydantic settings from .env
    │
    ├── module1_mitre/
    │   ├── schema.py                 # 14 node type models (Pydantic)
    │   ├── extended_parser.py        # STIX + CVE/CWE/CAPEC parser
    │   ├── neo4j_setup.py            # Constraints + fulltext indexes
    │   ├── importer.py               # Idempotent Neo4j MERGE
    │   └── pipeline.py               # MitreGraphPipeline().run()
    │
    ├── module2_report/
    │   ├── cti_models.py             # 7-type CtiErRe schema (Pydantic)
    │   ├── cti_extractor.py          # GPT-4o 2-pass NER+RE + prompts
    │   ├── graph_builder.py          # Entity dedup + graph assembly
    │   ├── neo4j_importer.py         # Import with confidence tracking
    │   └── pipeline.py               # ReportGraphPipeline().run()
    │
    ├── module3_mapping/
    │   ├── entity_resolver.py        # SAME_AS: 4-stage matching
    │   ├── ttp_aligner.py            # MAPS_TO: ID + BGE-M3 semantic
    │   ├── bridge_builder.py         # 5 bridge edge types
    │   └── pipeline.py               # MappingPipeline().run()
    │
    ├── module4_retrieval/
    │   ├── graphrag/
    │   │   ├── community_detector.py     # Louvain via networkx
    │   │   ├── community_summarizer.py   # GPT-4o community summaries
    │   │   ├── graphrag_retriever.py     # local/global/hybrid retrieval
    │   │   └── pipeline.py               # GraphRAGPipelineV2
    │   └── gnn/
    │       ├── model.py                  # DualGraphGNN architecture
    │       ├── graph_loader.py           # Neo4j → PyTorch tensors
    │       ├── trainer.py                # Link prediction training
    │       ├── retriever.py              # Attention + cosine scoring
    │       └── pipeline.py               # GNNPipeline
    │
    ├── module5_eval/
    │   ├── eval_dataset.py           # 15 queries with ground truth
    │   ├── mine1.py                  # KG completion metrics
    │   ├── mine2.py                  # Retrieval quality metrics
    │   ├── llm_judge.py              # GPT-4o 5-dim judge
    │   └── runner.py                 # EvaluationRunner.run_all()
    │
    ├── graph/
    │   ├── neo4j_client.py           # Neo4j Bolt client wrapper
    │   ├── mitre_importer.py
    │   └── report_importer.py
    │
    ├── retrieval/
    │   ├── dense_retriever.py        # OpenAI embeddings → Pinecone
    │   ├── sparse_retriever.py       # BM25 → Pinecone
    │   ├── graph_retriever.py        # Cypher-based graph traversal
    │   ├── rrf_fusion.py             # Reciprocal Rank Fusion
    │   ├── hyde.py                   # Hypothetical Document Embeddings
    │   └── query_router.py           # Route by query type
    │
    ├── generation/
    │   ├── context_assembler.py      # Build LLM context from results
    │   ├── answer_generator.py       # GPT-4o structured answer generation
    │   └── pipeline.py
    │
    ├── vectorstore/
    │   ├── encoder.py                # OpenAI text-embedding-3-small
    │   ├── indexer.py                # Batch index to Pinecone
    │   └── pinecone_client.py        # Pinecone hybrid (dense+sparse)
    │
    ├── reranker/
    │   └── colbert_reranker.py       # ColBERT reranking
    │
    ├── confidence/
    │   └── scorer.py                 # Answer confidence scoring
    │
    └── audit/
        └── logger.py                 # JSONL audit logging
```

---

## Troubleshooting

### Neo4j connection refused
```
neo4j.exceptions.ServiceUnavailable: Couldn't connect to localhost:7687
```
**Fix:** Start the Docker container:
```bash
docker start neo4j
# Wait ~10 seconds for startup, then retry
```

### Neo4j password rejected
```
neo4j.exceptions.AuthError: The client is unauthorized
```
**Fix:** Neo4j 5+ rejects `"neo4j"` as the password. The project uses `graphrag123`.
Check `.env`: `NEO4J_PASSWORD=graphrag123`

### Pinecone 400 error (empty sparse vector)
**Fix:** Already handled in `pinecone_client.py` — sparse vector is only included if it has values.

### GNN attention weights are uniform (all 1.0)
```
[M4-GNN] No saved attention weights found, using uniform. Retrain to persist them.
```
**Fix:** Run `python run_gnn.py --train` (or `--force-retrain` to overwrite existing).
The attention weights are now saved to `data/gnn/gnn_attentions.npy` on each training run.

### Windows encoding crash (Unicode chars in terminal)
Already fixed: all Unicode arrows (`→`), checkmarks (`✓`), and block chars (`█`) replaced with ASCII equivalents throughout the codebase.

### BGE-M3 unavailable (Module 3 / GNN)
```
[M3] Warning: embedding model unavailable. Using fuzzy only.
```
BGE-M3 is a large model (~2.2GB). If not installed or on low-RAM machines:
- Module 3 falls back to fuzzy matching only (still creates SAME_AS edges)
- GNN falls back to random 384-dim features (embeddings will be poor — install FlagEmbedding)
```bash
pip install FlagEmbedding
```

### Out of memory during GNN training
Reduce the node/edge limits in `graph_loader.py`:
```python
"LIMIT 50000"    # nodes — reduce to 20000
"LIMIT 500000"   # edges — reduce to 100000
```
Or reduce batch size in `trainer.py`: `batch_size=512`

---

## Infrastructure Summary

| Component | Tech | Config |
|-----------|------|--------|
| Graph database | Neo4j 5.x (Docker) | bolt://localhost:7687, pw: graphrag123 |
| Vector store | Pinecone | index: graphrag-cyber, dim: 1536, region: us-east-1 |
| Dense embeddings | OpenAI text-embedding-3-small | 1536-dim |
| Sparse embeddings | Pinecone BM25Encoder | params saved to data/bm25_params.json |
| Entity resolution | BGE-M3 (BAAI/bge-m3) | 1024-dim, cosine threshold 0.85 |
| GNN node features | BGE-M3 | 1024-dim → trained to 128-dim |
| LLM extraction | GPT-4o (gpt-4o-2024-11-20) | temp 0.05, JSON mode |
| LLM generation | GPT-4o | structured answer output |
| LLM judge | GPT-4o | 5-dim scoring |

# CTI Knowledge Graph — Papers, Repos, and Complete Run Guide

---

## PART 1: What is Inspired by What

### Module 1 — MITRE ATT&CK Knowledge Graph

| Component | Inspired By | Details |
|---|---|---|
| Overall ontology | **Paper: ATT&CK-KG** (Kurniawan et al., WU Wien) | `papers/attackg_paper (1).pdf` — 5-class OWL ontology: Tactic, Technique, Mitigation, AdversaryGroup, Software. We expand to 14 node types |
| RDF/OWL relationship types | **Paper: ATT&CK-KG** | `att:accomplishesTactic`, `att:preventsTechnique`, `att:usesTechnique`, `att:implementsTechnique`, `att:hasCAPEC` → translated to Neo4j edge types |
| STIX 2.1 parsing | **Repo: cti-kb** (EricssonResearch) | `cti-kb/main.py` — loading ATT&CK STIX bundle via `mitreattack-python`, building id lookups. We extend to DataSources, DataComponents, CAPEC |
| Neo4j schema + MERGE patterns | **Repo: cti-kb** | The MERGE-based import with `source=MITRE_STIX` provenance tracking pattern |
| CAPEC → Technique linking | **Paper: ATT&CK-KG** | `att:hasCAPEC` relationship — we extract CAPEC refs from technique external_references |
| Fulltext indexes | **Repo: graphrag-cyber (existing)** | `src/graph/neo4j_client.py` setup_schema already creates `technique_fulltext` — extended to 6 indexes |

---

### Module 2 — Threat Report Graph Pipeline

| Component | Inspired By | Details |
|---|---|---|
| 7-entity CTI schema (TA/IS/AC/TO/MW/VUL/TOB) | **Paper: CtiErRe** (Liu et al., PeerJ CS 2025) | `papers/peerj-cs-11-2769.pdf` — Section 3.2 "Threat Entity Types". Exact 7-type taxonomy |
| 20 relationship types | **Paper: CtiErRe** | `papers/peerj-cs-11-2769.pdf` — Table 2: "TA uses AC/TO/VUL/MW/TOB/IS", "IS uses AC/TO/VUL/MW", etc. |
| GCN + BERT feature fusion concept | **Paper: CtiErRe** | LayerNorm fusion of GCN domain-knowledge features with BERT token features → we implement the schema, use GPT-4o instead of training a NER model |
| Two-pass extraction (entities → relations) | **Paper: AttacKG** (Li et al., Zhejiang/NUS) | `papers/paper363.pdf` — Section 3: "IoC Recognition → Entity Extraction → Dependency Extraction" pipeline |
| Attack graph construction from CTI text | **Paper: AttacKG** | Section 3.1 "Attack Graph Parser" — 5-stage pipeline. We approximate with LLM extraction producing `attack_steps[]` |
| IoC deduplication across chunks | **Paper: AttacKG** | Section 3.2 "Graph-level Processing → Graph Simplification" — merging duplicate nodes |
| Technique identification from description | **Paper: AttacKG** | Section 3.2 "Technique Templates" — we implement this as the TTPAligner in Module 3 |
| Document loading + chunking | **Repo: graphrag-cyber (existing)** | `src/ingest/doc_loader.py` (DocumentLoader) + `src/ingest/chunker.py` (SentenceChunker) — reused directly |
| GPT-4o structured extraction | **Repo: graphrag-cyber (existing)** | `src/ingest/gpt_extractor.py` (GPT4oExtractor) — we extend the schema from 6 types to the full CtiErRe 7-type schema |
| STIX 2.1 relationship conventions | **Repo: Threat-Intelligence-Knowledge-Graphs** (imouiche) | STIX entity types and relationship naming (CONDUCTED, DEPLOYED, ATTRIBUTED_TO) |

---

### Module 3 — Graph Fusion & Mapping

| Component | Inspired By | Details |
|---|---|---|
| SAME_AS entity bridging concept | **Paper: ATT&CK-KG** | The paper creates links between alert-derived entities and ATT&CK taxonomy nodes — we generalize this to all entity types |
| TTP mapping via semantic similarity | **Repo: graphrag-cyber (existing)** | `src/ingest/ttp_mapper.py` (TTPMapper) — BGE-M3 cosine similarity against technique embeddings. We extend with ID-first matching and more entity types |
| BGE-M3 embedding model | **Repo: graphrag-cyber (existing)** | `settings.bge_model_name = "BAAI/bge-m3"` — already used for TTP mapping, extended to entity resolution |
| Fuzzy matching (rapidfuzz) | **Repo: graphrag-cyber (existing)** | `requirements.txt` already had `rapidfuzz>=3.9.3` — we use it for alias matching in entity resolution |
| CVE → Technique linking | **Paper: CVE-KGRAG** (Yuning-J repo) | Concept of linking CVE nodes to ATT&CK techniques via EXPLOITS relationship |
| Attack chain reconstruction | **Paper: AttacKG** | Section 3.2 "Technique Knowledge Graph construction" — deriving actor→technique paths via multi-hop traversal |
| OBSERVED_USING propagation | **Paper: ATT&CK-KG** | Alert→Technique linking via SIGMA rules translated to SPARQL — we propagate via SAME_AS instead |
| Confidence scoring on edges | **Repo: graphrag-cyber (existing)** | `src/graph/report_importer.py` already stores `confidence` on edges — we carry this through all bridge edges |

---

### Module 4a — GraphRAG Pipeline

| Component | Inspired By | Details |
|---|---|---|
| Community detection (Louvain) | **Microsoft GraphRAG paper/repo** | Core idea: partition graph into communities, summarize each with LLM, use summaries as global context |
| LLM community summarization | **Microsoft GraphRAG repo** | `microsoft/graphrag` — `_summarize_communities()` generates reports per community |
| Local vs Global retrieval modes | **Microsoft GraphRAG repo** | Local = entity-centric k-hop expansion. Global = community-report semantic search |
| Community report nodes | **Microsoft GraphRAG repo** | `CommunityReport` node type (we store in Neo4j, they use parquet/CSV) |
| RRF fusion across channels | **Repo: graphrag-cyber (existing)** | `src/retrieval/rrf_fusion.py` — Reciprocal Rank Fusion with weighted channels |
| Dense + Sparse + Graph retrieval | **Repo: graphrag-cyber (existing)** | `src/retrieval/retrieval_engine.py` — 3-channel parallel retrieval already built |
| HyDE (Hypothetical Document Embedding) | **Repo: graphrag-cyber (existing)** | `src/retrieval/hyde.py` — already implemented, we wire it into GraphRAGPipelineV2 |
| ColBERT/cross-encoder reranking | **Repo: graphrag-cyber (existing)** | `src/reranker/colbert_reranker.py` — `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Query routing (sparse/dense/graph weights) | **Repo: graphrag-cyber (existing)** | `src/retrieval/query_router.py` — classifies query type, sets channel weights |
| K-hop subgraph expansion | **Repo: cti-kb** + **Paper: AttacKG** | Graph traversal patterns for neighborhood context — ATT&CK-KG paper uses 1-2 hop paths |

---

### Module 4b — GNN Pipeline

| Component | Inspired By | Details |
|---|---|---|
| DualGraphGNN architecture | **Repo: viyer repo** (`pahalgam_gnn/core/gnn_model.py`) | Exact 2-layer GCN with `FC(384→256)→ReLU→Dropout→MP→FC(256→128)→ReLU→Attention` |
| Message passing (scatter_add) | **Repo: viyer repo** (`gnn_model.py` lines 65-80) | Custom `h = OWN_WEIGHT·h + (1-OWN_WEIGHT)·(agg/deg)` — no PyG required |
| α·attention + (1-α)·cosine scoring | **Repo: viyer repo** (`core/config.py` QUERY_ALPHA=0.45) | `score = 0.45·attn + 0.55·cosine` — direct port |
| Node features from sentence-transformers | **Repo: viyer repo** (`core/config.py` EMBED_MODEL = "all-MiniLM-L6-v2") | We upgrade from MiniLM to BGE-M3 for richer features |
| Combined MITRE + report graph | **Repo: viyer repo** (`pahalgam_dual_gnn.py`) | "Dual graph" concept: MITRE nodes + Pahalgam advisory nodes + bridge edges |
| Self-supervised link prediction training | **Paper: CtiErRe** (Section 4: GCN training) + **Repo: mitre-gnn-analysis** | GCN trained on KG link prediction; viyer repo uses it for embeddings |
| Edge-type confidence weighting | **Paper: CtiErRe** + **Paper: ATT&CK-KG** | Edge type carries semantic weight (high-confidence MITRE USES vs lower-confidence REPORT edges) |
| Attention head for node importance | **Repo: viyer repo** (`gnn_model.py` lines 43-48) | `attention = FC(128→64)→ReLU→FC(64→1)→Sigmoid` — direct port |
| GNN for CTI threat classification | **Paper: CtiErRe** | Section 4.1: "GCN integrates domain knowledge embedding" — we implement the full pipeline |
| LayerNorm after message passing | **Paper: CtiErRe** | Figure 3: LayerNorm applied after GCN+BERT feature fusion — we add LayerNorm after each GNN layer |

---

### Module 5 — Evaluation

| Component | Inspired By | Details |
|---|---|---|
| MRR, Hits@K (MINE1) | **Repo: viyer repo** (`mitre_automated_metrics.py`, `mitre_triple_evaluator.py`) | Standard KG completion metrics — viyer repo already implements these on ATT&CK |
| Precision@K, NDCG@K, MAP (MINE2) | **Repo: viyer repo** (`mitre_rag_vs_graph_comparison.py`, `quick_eval.py`) | RAG vs Graph retrieval comparison framework — we extend to GraphRAG vs GNN |
| LLM-as-Judge framework | **Repo: viyer repo** (`mitre_llm_judge.py`) | GPT-4o scoring on faithfulness, relevance, completeness — we add accuracy + usefulness dimensions |
| Head-to-head comparison | **Repo: viyer repo** (`mitre_integrated_evaluation.py`) | Direct pipeline comparison with win/loss/tie counting |
| FACTUAL / REASONING / ANALYTICAL tiers | **Repo: viyer repo** (query categorization in multiple eval scripts) | Query difficulty stratification |
| Technique coverage metric | **Paper: AttacKG** | Section 5 evaluates technique identification F1 — we adapt to coverage % in generated answers |

---

## PART 2: Complete Run Guide

### Prerequisites

```
Neo4j running on localhost:7687  (password: graphrag123)
OPENAI_API_KEY in .env
PINECONE_API_KEY in .env
Python 3.10+
MITRE STIX file at data/mitre/enterprise-attack.json
```

---

### Step 0: Environment Setup

```bash
cd C:\Users\Samarth\Desktop\grpahragv2\graphrag-cyber

# Install all dependencies
pip install -r requirements.txt

# Install spaCy English model (needed for chunker)
python -m spacy download en_core_web_sm

# Verify .env has correct values
# Your .env already exists with real keys — no changes needed
# Neo4j password is: graphrag123
```

**Start Neo4j (if not already running):**
```bash
# If using Docker:
docker run --name neo4j -p 7474:7474 -p 7687:7687 ^
  -e NEO4J_AUTH=neo4j/graphrag123 ^
  -e NEO4J_PLUGINS='["apoc"]' ^
  -d neo4j:5

# Verify Neo4j is up:
# Open browser: http://localhost:7474
# Login: neo4j / graphrag123
```

**Verify MITRE data exists:**
```bash
# Should already be there:
ls data/mitre/enterprise-attack.json

# If missing, download:
curl -L https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json \
  -o data/mitre/enterprise-attack.json
```

---

### Step 1: Run Module 1 — MITRE ATT&CK Graph

This parses the STIX bundle and loads everything into Neo4j.

```bash
cd C:\Users\Samarth\Desktop\grpahragv2\graphrag-cyber
python run_pipeline.py --module 1
```

**What happens:**
1. Sets up Neo4j constraints + 6 fulltext indexes
2. Parses STIX: ~14 tactics, ~760 techniques (incl. sub-techniques), ~150 actors, ~600 malware, ~80 tools, ~40 campaigns, ~400 mitigations, data sources, CAPEC nodes
3. Imports all nodes and relationship edges via MERGE (idempotent — safe to re-run)

**Expected output:**
```
[M1] === Parsing MITRE ATT&CK STIX Bundle ===
  [M1] Parsed 14 tactics
  [M1] Parsed 763 techniques (incl. sub-techniques)
  [M1] Parsed 152 threat actors
  [M1] Parsed 618 malware
  ...
[M1] Import complete.
[M1] Graph statistics:
  Technique: 763
  Malware: 618
  ThreatActor: 152
  ...
```

**Verify in Neo4j browser:**
```cypher
MATCH (n) RETURN labels(n)[0] as label, count(n) ORDER BY count(n) DESC
MATCH ()-[r]->() RETURN type(r), count(r) ORDER BY count(r) DESC
```

---

### Step 2: Run Module 2 — Threat Report Graph

This extracts CTI entities from your threat reports using GPT-4o.

```bash
# Option A: Process specific files
python run_pipeline.py --module 2 --report-files data/reports/pahalgam_report.txt

# Option B: Process entire reports directory
python run_pipeline.py --module 2 --reports-dir data/reports/

# Option C: Use the existing pahalgam advisory
python run_pipeline.py --module 2 --report-files data/reports/pahalgam_advisory.pdf
```

**What happens per file:**
1. Loads document (PDF/TXT/HTML)
2. Chunks into ~500-word sentence-boundary-aligned chunks with 80-word overlap
3. For each chunk: GPT-4o extracts TA/IS/AC/TO/MW/VUL/TOB entities + relationships (two API calls per chunk)
4. Deduplicates entities across chunks (canonical name matching)
5. Saves `data/processed/cti_graphs/<doc_id>.json`
6. Imports graph to Neo4j with provenance (source=REPORT_NLP, source_doc, confidence)

**Expected output per chunk:**
```
  [M2] Processing chunk 1/8...
  Chunk pahalgam_report_chunk_0001: 2 TA, 1 IS, 1 AC, 3 TO, 2 MW, 1 VUL, 4 TOB, 7 IoC
  [M2] Building CTI document graph for: pahalgam_report
  [M2] Graph: 3 TA, 1 IS, 2 AC, 4 TO, 3 MW, 2 VUL, 6 TOB, 12 IoC, 18 rels
  [M2] Imported 31 nodes, 18 edges
```

**Verify:**
```cypher
MATCH (n) WHERE n.source = 'REPORT_NLP'
RETURN labels(n)[0] as label, count(n) ORDER BY count(n) DESC
```

---

### Step 3: Run Module 3 — Graph Fusion

This links the report graph to the MITRE graph via bridge edges.

```bash
python run_pipeline.py --module 3
```

**What happens (3 steps in sequence):**

**Step 3a: Entity Resolution** — Creates SAME_AS edges
- `ThreatActor (report) → ThreatActor (MITRE)`: "APT36" → G0134
- `Malware (report) → Malware (MITRE)`: "Crimson RAT" → S0115
- 4-stage matching: exact name → alias → fuzzy (88%) → BGE-M3 embedding (0.85 cosine)
- Takes ~5 minutes (BGE-M3 encodes all MITRE nodes once)

**Step 3b: TTP Alignment** — Creates MAPS_TO edges
- `Vulnerability → Technique`: CVE-2023-XXXX → T1190 (Exploit Public-Facing Application)
- `AttackCampaign → Technique`: "Operation Pahalgam" → T1566 (Phishing)
- `Malware/Tool → Technique`: via STIX software ID or BGE-M3 semantic (0.68 threshold)

**Step 3c: Bridge Building** — Creates derived traversal edges
- `EXPLOITS_TECHNIQUE`: Vulnerability → Technique (direct path)
- `OBSERVED_USING`: propagated via SAME_AS (if report TA = MITRE TA, copy USES edges)
- `ATTACK_CHAIN`: TA → Campaign → Software → Technique (multi-hop)
- `SAME_AS` (CVE): Vulnerability → CVE node (exact CVE ID match)
- `CROSS_REF`: AttackCampaign → Campaign (name matching)

**Expected output:**
```
[M3] === Entity Resolution ===
  [M3] SAME_AS: 'APT36' → G0134 (exact, 0.99)
  [M3] SAME_AS: 'Pakistan Cyber Force' → G0059 (fuzzy, 0.82)
  Created 4 SAME_AS edges: ThreatActor->ThreatActor

[M3] === TTP Alignment ===
  [M3] Mapped 2 vulnerabilities to techniques
  [M3] Mapped 1 attack campaigns to techniques

[M3] === Bridge Building ===
  [M3] Created 2 EXPLOITS_TECHNIQUE bridges
  [M3] Propagated 45 OBSERVED_USING edges via SAME_AS
  [M3] Created 8 ATTACK_CHAIN edges
```

**Verify the connected graph:**
```cypher
// See attack chain from report actor to MITRE technique
MATCH (ta:ThreatActor {name: 'APT36'})-[r:SAME_AS]->(mitre_ta:ThreatActor)
MATCH (mitre_ta)-[:USES]->(tech:Technique)
RETURN ta.name, mitre_ta.mitre_id, tech.mitre_id, tech.name
LIMIT 10

// Full cross-graph path
MATCH path = (ta:ThreatActor)-[:CONDUCTED]->(ac:AttackCampaign)
             -[:USES]->(mw:Malware)-[:MAPS_TO]->(tech:Technique)
RETURN path LIMIT 5
```

---

### Step 4a: Run Module 4 — GraphRAG Pipeline

**One-time setup** (community detection + LLM summarization):
```bash
python run_pipeline.py --module 4 --module4-mode graphrag --graphrag-setup
```

**What happens during setup:**
1. Exports entire Neo4j graph to networkx (~2-5 min for large graphs)
2. Runs Louvain community detection (finds natural clusters)
3. For each community ≥3 nodes: calls GPT-4o to write a threat intelligence summary
4. Stores `CommunityReport` nodes in Neo4j
5. Indexes community summaries in BGE-M3 for semantic search
6. Typical result: 20-80 communities depending on graph size

**Expected setup output:**
```
[M4-GraphRAG] Exported graph: 1240 nodes, 8930 edges
[M4-GraphRAG] Running Louvain on 1182 nodes...
[M4-GraphRAG] Found 43 communities
  Community 0: 87 nodes (sample: ['Technique::T1566', 'Technique::T1598', ...])
  Community 1: 64 nodes (sample: ['ThreatActor::APT36', 'Malware::Crimson RAT', ...])
[M4-GraphRAG] Summarizing 43 communities...
  Summarizing community 1 (64 nodes)...
[M4-GraphRAG] Generated 43 community reports
```

**Run a query via GraphRAG:**
```bash
python run_pipeline.py --query "What techniques does APT36 use to target India?" --pipeline-type graphrag
```

**Or in Python:**
```python
from src.module4_retrieval.graphrag.pipeline import GraphRAGPipelineV2
pipeline = GraphRAGPipelineV2()
# Skip setup if already done:
# pipeline.setup()
result = pipeline.query("What techniques does APT36 use?", mode="hybrid")
print(result["answer"])
```

---

### Step 4b: Run Module 4 — GNN Pipeline

**Train the GNN:**
```bash
python run_pipeline.py --module 4 --module4-mode gnn --gnn-train
```

**What happens:**
1. Loads all nodes from Neo4j (all 16 label types)
2. Computes BGE-M3 embeddings for every node (text = "Label: Name [ID]: description")
3. Builds COO edge index with edge-type confidence weights
4. Trains DualGraphGNN for 30 epochs via link prediction (positive edges vs random negatives)
5. Saves:
   - `data/gnn/gnn_model.pt` — trained weights
   - `data/gnn/gnn_embeddings.npy` — final node embeddings (N × 128)
   - `data/gnn/gnn_metadata.json` — node_id_map + node_metadata

**Training progress:**
```
[M4-GNN] Graph ready: 1240 nodes, 17860 edges (bidirectional), feature_dim=1024
[M4-GNN] Training: 1240 nodes, 17860 edges, 1240 training pairs, 30 epochs
  Epoch 1/30 | Loss: 0.6821
  Epoch 5/30 | Loss: 0.4203
  Epoch 10/30 | Loss: 0.3187
  ...
  Epoch 30/30 | Loss: 0.2104
[M4-GNN] Training complete. Best loss: 0.2014
```

**Run a query via GNN:**
```bash
python run_pipeline.py --query "What malware does APT36 deploy?" --pipeline-type gnn
```

**Retrain if needed:**
```bash
python run_pipeline.py --module 4 --module4-mode gnn --gnn-retrain
```

---

### Step 5: Run Module 5 — Evaluation

**Run all evaluations:**
```bash
python run_pipeline.py --module 5 --eval-mine1 --eval-mine2 --eval-judge
```

**Or run individual evaluations:**

```bash
# MINE1 only (KG completion — no pipeline needed, just GNN embeddings)
python run_pipeline.py --module 5 --eval-mine1

# MINE2 only (retrieval comparison — needs both pipelines loaded)
python run_pipeline.py --module 5 --eval-mine2

# LLM Judge only (answer quality — needs both pipelines)
python run_pipeline.py --module 5 --eval-judge

# Filter by query tier
python run_pipeline.py --module 5 --eval-judge --eval-tiers FACTUAL REASONING

# Save results to custom path
python run_pipeline.py --module 5 --eval-mine1 --eval-judge --save-eval data/eval/my_results.json
```

**Results are saved to** `data/eval/results.json` with:
- MINE1: MRR, Hits@1/5/10 per relationship type
- MINE2: P@5/10/20, NDCG@5/10/20, MAP, MRR per retriever + comparison table
- LLM Judge: 5-dim scores per query + aggregate + tier breakdown + head-to-head

**Example results summary:**
```
EVALUATION SUMMARY
==================
--- MINE1: KG Completion ---
  mine1_kg:
    ThreatActor_USES_Technique: MRR=0.412 | Hits@1=0.210 | Hits@10=0.680
    Malware_USES_Technique: MRR=0.387 | Hits@1=0.195 | Hits@10=0.641
  mine1_cross:
    Vulnerability_MAPS_TO_Technique: MRR=0.341 | Hits@1=0.170 | Hits@10=0.590

--- MINE2: Retrieval ---
  GraphRAG-Hybrid: P@10=0.612 | NDCG@10=0.671 | MAP=0.543 | MRR=0.724
  GNN:             P@10=0.583 | NDCG@10=0.634 | MAP=0.511 | MRR=0.698
  Baseline-Graph:  P@10=0.481 | NDCG@10=0.521 | MAP=0.413 | MRR=0.601

--- LLM Judge: Answer Quality ---
  GraphRAG-V2: overall=3.82/5 | faithfulness=3.91 | tech_cov=0.743
  GNN-V1:      overall=3.54/5 | faithfulness=3.62 | tech_cov=0.681

  Head-to-Head: GraphRAG-V2 wins 9 | GNN-V1 wins 4 | Ties: 2
```

---

### Full Pipeline (All Modules At Once)

```bash
# Complete pipeline with a reports directory
python run_pipeline.py --module all \
  --reports-dir data/reports/ \
  --graphrag-setup \
  --gnn-train \
  --eval-mine1 --eval-mine2 --eval-judge

# Complete pipeline with specific files
python run_pipeline.py --module all \
  --report-files data/reports/pahalgam_report.txt data/reports/pahalgam_advisory.pdf \
  --graphrag-setup \
  --gnn-train
```

---

### Module-by-Module Python API

```python
# Module 1
from src.module1_mitre.pipeline import MitreGraphPipeline
MitreGraphPipeline().run()

# Module 2
from src.module2_report.pipeline import ReportGraphPipeline
pipeline = ReportGraphPipeline()
pipeline.run(["data/reports/report.pdf"])
# or
pipeline.run_from_reports_dir("data/reports/")

# Module 3
from src.module3_mapping.pipeline import MappingPipeline
MappingPipeline().run()

# Module 4a — GraphRAG
from src.module4_retrieval.graphrag.pipeline import GraphRAGPipelineV2
p = GraphRAGPipelineV2()
p.setup()                                      # one-time
result = p.query("APT36 techniques?")
result = p.query("APT36 techniques?", mode="local")   # k-hop only
result = p.query("Major threat clusters?", mode="global")  # community only

# Module 4b — GNN
from src.module4_retrieval.gnn.pipeline import GNNPipeline
p = GNNPipeline()
p.train()                                      # one-time (or force_retrain=True)
result = p.query("APT36 techniques?")

# Module 5 — Evaluation
from src.module5_eval.runner import EvaluationRunner
runner = EvaluationRunner()
results = runner.run_all(run_mine1=True, run_mine2=True, run_judge=True)
runner.save_results(results)

# Individual MINE2 evaluation with a custom retriever
from src.module5_eval.mine2 import MINE2Evaluator
evaluator = MINE2Evaluator(ks=[5, 10, 20])
result = evaluator.evaluate_retriever(
    retriever_fn=lambda q: my_pipeline.retrieve(q),
    retriever_name="MyPipeline"
)
```

---

### Troubleshooting

| Error | Fix |
|---|---|
| `Neo4j connection refused` | Start Neo4j. Docker: `docker start neo4j` |
| `Failed to fit BM25` | Run the old Pinecone indexer first: `python -m src.vectorstore.run_indexing` |
| `GNN embeddings not found` | Run `python run_pipeline.py --module 4 --gnn-train` |
| `No community reports found` | Run `python run_pipeline.py --module 4 --graphrag-setup` |
| `networkx not available` | `pip install networkx>=3.0` |
| `torch not available` | `pip install torch` (CPU version is fine) |
| `MINE1: no embeddings` | Must run GNN training (Module 4b) before MINE1 evaluation |
| `Fulltext index error in Neo4j` | Re-run Module 1 (`--module 1`) to recreate indexes |
| Module 2 uses too many API tokens | Reduce `CHUNK_SIZE=300` in `.env`, or process fewer files |
| `spacy sentencizer not found` | `python -m spacy download en_core_web_sm` |

---

### Data Files Reference

```
graphrag-cyber/
├── .env                              ← API keys (already populated)
├── data/
│   ├── mitre/
│   │   └── enterprise-attack.json   ← MITRE STIX bundle (input for Module 1)
│   ├── reports/
│   │   ├── pahalgam_report.txt      ← Main threat report (input for Module 2)
│   │   └── pahalgam_advisory.pdf   ← Advisory PDF (input for Module 2)
│   ├── processed/
│   │   ├── mitre_*.json             ← Parsed MITRE data (old pipeline)
│   │   └── cti_graphs/
│   │       └── *.json               ← CTI document graphs (Module 2 output)
│   ├── gnn/
│   │   ├── gnn_model.pt             ← Trained GNN weights (Module 4b output)
│   │   ├── gnn_embeddings.npy       ← Node embeddings (Module 4b output)
│   │   └── gnn_metadata.json        ← Node metadata (Module 4b output)
│   ├── eval/
│   │   └── results.json             ← Evaluation results (Module 5 output)
│   ├── bm25_params.json             ← BM25 model (existing, for Pinecone)
│   └── audit.jsonl                  ← Query audit log
└── src/
    ├── module1_mitre/               ← Module 1 (6 files)
    ├── module2_report/              ← Module 2 (6 files)
    ├── module3_mapping/             ← Module 3 (5 files)
    ├── module4_retrieval/
    │   ├── graphrag/                ← Module 4a (5 files)
    │   └── gnn/                     ← Module 4b (6 files)
    ├── module5_eval/                ← Module 5 (6 files)
    └── [existing pipeline files]    ← Retrieval, generation, vectorstore, graph
```

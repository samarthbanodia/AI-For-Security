"""
GraphRAG + LLM Pipeline — Standalone Script
=============================================
Runs the full Microsoft GraphRAG-style retrieval + GPT-4o answer generation.

WHAT HAPPENS INTERNALLY (fully transparent):
  1. Louvain community detection on the Neo4j graph
  2. GPT-4o summarizes each community into a CommunityReport node
  3. For a query:
       a. LOCAL:  find seed entities → k-hop Neo4j subgraph expansion
       b. GLOBAL: embed query with BGE-M3 → cosine search over community summaries
       c. HYBRID: merge local + global
       d. DENSE:  OpenAI text-embedding-3-small → Pinecone ANN search
       e. SPARSE: BM25 → Pinecone sparse search
       f. FUSION: RRF (Reciprocal Rank Fusion) across all 3 channels
       g. RERANK: cross-encoder ms-marco-MiniLM-L-6-v2 re-scores top candidates
       h. ANSWER: GPT-4o generates structured CTI answer with claims + TTPs
       i. CONFIDENCE: multi-signal scoring (source diversity, coverage, claim count)

PREREQUISITE: Modules 1-3 must be run first (Neo4j graph must exist).

Usage:
  # One-time setup (detect communities + generate summaries):
  python run_graphrag.py --setup

  # Query:
  python run_graphrag.py --query "What techniques does APT36 use?"

  # Setup then query:
  python run_graphrag.py --setup --query "Explain the Pahalgam attack chain"

  # Force re-run community detection (e.g. after new reports are added):
  python run_graphrag.py --setup --force-setup --query "..."

  # Use local-only or global-only retrieval mode:
  python run_graphrag.py --query "..." --mode local
  python run_graphrag.py --query "..." --mode global
  python run_graphrag.py --query "..." --mode hybrid   (default)

  # Batch queries from a file (one query per line):
  python run_graphrag.py --query-file queries.txt

  # Save answer to JSON:
  python run_graphrag.py --query "..." --output results/answer.json
"""

import argparse
import json
import os
import sys
import time


# ── Pretty print helpers ──────────────────────────────────────────────────────

def section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")

def step(n: int, total: int, msg: str):
    print(f"\n  [{n}/{total}] {msg}")

def info(msg: str):
    print(f"  • {msg}")

def warn(msg: str):
    print(f"  [!] {msg}")

def print_answer(result: dict):
    """Print a structured CTI answer in readable format."""
    print(f"\n{'─'*70}")
    print(f"QUERY: {result['query']}")
    print(f"{'─'*70}")

    answer = result.get("answer", {})
    if isinstance(answer, dict):
        summary = answer.get("summary", "")
        if summary:
            print(f"\n{summary}\n")

        ttps = answer.get("ttp_analysis", [])
        if ttps:
            print(f"TECHNIQUES ({len(ttps)} found):")
            for t in ttps[:10]:
                tid   = t.get("technique_id", "")
                name  = t.get("name", "")
                tac   = t.get("tactic", "")
                evid  = t.get("evidence", "")[:120]
                print(f"  {tid:12s} {name:35s} [{tac}]")
                if evid:
                    print(f"             {evid}")

        findings = answer.get("key_findings", [])
        if findings:
            print(f"\nKEY FINDINGS:")
            for f in findings[:5]:
                src = f.get("source", "")
                print(f"  • {f.get('finding','')}")
                if src:
                    print(f"    source: {src}")

        attr = answer.get("attribution", {})
        if attr.get("primary_actor"):
            print(f"\nATTRIBUTION: {attr['primary_actor']}")
            print(f"  {attr.get('reasoning','')[:200]}")

        mitigations = answer.get("mitigations", [])
        if mitigations:
            print(f"\nMITIGATIONS:")
            for m in mitigations[:5]:
                print(f"  {m.get('mitre_id',''):8s} [{m.get('priority','').upper():6s}] "
                      f"{m.get('name','')} — {m.get('rationale','')[:100]}")

        gaps = answer.get("evidence_gaps", [])
        if gaps:
            print(f"\nEVIDENCE GAPS:")
            for g in gaps[:3]:
                print(f"  • {g}")
    else:
        print(answer)

    conf   = result.get("confidence", {})
    meta   = result.get("retrieval_metadata", {})
    rerank = result.get("reranking_metadata", {})
    print(f"\n{'─'*70}")
    print(f"Confidence : {conf.get('overall', 0):.3f}  ({conf.get('label', '')})")
    print(f"Retrieval  : {meta.get('graphrag_count',0)} GraphRAG  "
          f"+ {meta.get('dense_count',0)} dense  "
          f"+ {meta.get('sparse_count',0)} sparse  "
          f"→ {meta.get('fused_count',0)} fused  "
          f"→ {rerank.get('top_k',0)} reranked  "
          f"(dropped {rerank.get('dropped',0)})")
    print(f"Mode       : {result.get('retrieval_mode','hybrid')}")
    print(f"Latency    : {result.get('latency_ms',0)}ms")
    print(f"Run ID     : {result.get('run_id','')}")


# ── Setup: community detection + summarization ────────────────────────────────

def run_setup(pipeline, force: bool = False):
    section("GRAPHRAG SETUP: Community Detection + Summarization")

    print("""
  This step runs ONCE (or when the graph changes significantly):

  Step 1 — Export Neo4j graph to NetworkX
  Step 2 — Run Louvain community detection (modularity maximization)
  Step 3 — For each community: call GPT-4o to write a CommunityReport
  Step 4 — Embed all community summaries with BGE-M3 for semantic search
  Step 5 — Store CommunityReport nodes back in Neo4j
    """)

    if force:
        # Wipe existing community reports so setup re-runs
        try:
            pipeline.neo4j.run("MATCH (cr:CommunityReport) DETACH DELETE cr")
            info("Cleared existing CommunityReport nodes (--force-setup)")
        except Exception as e:
            warn(f"Could not clear community reports: {e}")

    pipeline.setup(run_community_detection=True, run_summarization=True)
    info("Setup complete. Community reports stored in Neo4j.")


# ── Single query ──────────────────────────────────────────────────────────────

def run_query(pipeline, query: str, mode: str = "hybrid", output_path: str | None = None):
    section(f"GRAPHRAG QUERY  [{mode.upper()} mode]")
    print(f"""
  Pipeline internals for this query:

  [1] GraphRAG-LOCAL  -> extract entities from query -> Neo4j k-hop expansion
  [2] GraphRAG-GLOBAL -> BGE-M3 embed query -> cosine over community summaries
  [3] DENSE           -> OpenAI embed -> Pinecone ANN (top-40)
  [4] SPARSE          -> BM25 -> Pinecone sparse (top-80)
  [5] RRF FUSION      -> merge all channels with weighted Reciprocal Rank Fusion
  [6] RERANK          -> cross-encoder ms-marco-MiniLM-L-6-v2 re-scores
  [7] ANSWER          -> GPT-4o structured CTI answer generation
  [8] CONFIDENCE      -> multi-signal scoring
    """)

    result = pipeline.query(query, retrieval_mode=mode)
    print_answer(result)

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str)
        info(f"Saved to {output_path}")

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="GraphRAG + LLM — CTI Query Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--setup", action="store_true",
                        help="Run community detection + LLM summarization (one-time)")
    parser.add_argument("--force-setup", action="store_true",
                        help="Force re-run setup even if communities already exist")
    parser.add_argument("--query", default=None,
                        help="Natural language query")
    parser.add_argument("--query-file", default=None,
                        help="Text file with one query per line")
    parser.add_argument("--mode", default="hybrid",
                        choices=["local", "global", "hybrid"],
                        help="Retrieval mode (default: hybrid)")
    parser.add_argument("--output", default=None,
                        help="Save JSON answer to this path")
    args = parser.parse_args()

    if not args.setup and not args.query and not args.query_file:
        parser.print_help()
        print("\n  Example: python run_graphrag.py --setup --query \"What techniques does APT36 use?\"")
        sys.exit(0)

    section("GRAPHRAG + LLM PIPELINE  —  CTI Knowledge Graph")
    print("""
  Model stack:
    • Graph DB      : Neo4j (bolt://localhost:7687)
    • LLM           : gpt-4o-2024-11-20  (community summaries + answer generation)
    • Dense embed   : text-embedding-3-small (OpenAI, 1536-dim) → Pinecone
    • Sparse embed  : BM25 (pinecone-text) → Pinecone
    • Graph embed   : BGE-M3 (BAAI/bge-m3, 1024-dim) → community semantic search
    • Reranker      : cross-encoder/ms-marco-MiniLM-L-6-v2
    • Fusion        : RRF (k=60) with route-adaptive channel weights
    """)

    # Import after printing banner so first output is always visible
    print("  Loading pipeline...", flush=True)
    from src.module4_retrieval.graphrag.pipeline import GraphRAGPipelineV2
    pipeline = GraphRAGPipelineV2()

    try:
        if args.setup or args.force_setup:
            run_setup(pipeline, force=args.force_setup)

        if args.query:
            run_query(pipeline, args.query, mode=args.mode, output_path=args.output)

        if args.query_file:
            if not os.path.exists(args.query_file):
                warn(f"Query file not found: {args.query_file}")
            else:
                with open(args.query_file, encoding="utf-8") as f:
                    queries = [l.strip() for l in f if l.strip() and not l.startswith("#")]
                section(f"BATCH MODE — {len(queries)} queries from {args.query_file}")
                all_results = []
                for i, q in enumerate(queries, 1):
                    print(f"\n{'─'*70}")
                    print(f"  Query {i}/{len(queries)}: {q}")
                    r = run_query(pipeline, q, mode=args.mode)
                    all_results.append(r)
                    time.sleep(0.5)  # small pause between GPT-4o calls

                if args.output:
                    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
                    with open(args.output, "w", encoding="utf-8") as f:
                        json.dump(all_results, f, indent=2, default=str)
                    info(f"All {len(all_results)} answers saved to {args.output}")

    finally:
        pipeline.close()


if __name__ == "__main__":
    main()

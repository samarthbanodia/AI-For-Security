"""
Main Pipeline Orchestrator
============================
Runs all 5 modules in sequence. Each module can be run independently.

Usage:
    python run_pipeline.py [OPTIONS]

Options:
    --module 1|2|3|4|5|all     Run specific module(s) (default: all)
    --module4-mode graphrag|gnn|both  Which M4 pipeline to run (default: both)
    --report-files FILE [FILE ...]    Threat report files for Module 2
    --reports-dir DIR                 Directory of threat reports for Module 2
    --graphrag-setup                  Run community detection + summarization (M4)
    --gnn-train                       Train GNN (M4)
    --gnn-retrain                     Force retrain GNN (M4)
    --eval-mine1                      Run MINE1 evaluation (M5)
    --eval-mine2                      Run MINE2 evaluation (M5)
    --eval-judge                      Run LLM judge evaluation (M5)
    --eval-tiers FACTUAL REASONING ANALYTICAL  Filter eval query tiers (M5)
    --query QUERY                     Run a single query through the active pipeline

Examples:
    python run_pipeline.py --module 1
    python run_pipeline.py --module 2 --report-files data/reports/report.pdf
    python run_pipeline.py --module 3
    python run_pipeline.py --module 4 --graphrag-setup --gnn-train
    python run_pipeline.py --module 5 --eval-judge --eval-tiers FACTUAL REASONING
    python run_pipeline.py --module all --report-files data/reports/*.pdf
    python run_pipeline.py --query "What techniques does APT36 use?"
"""

import argparse
import sys
import json
import glob
import os


def _neo4j_count(label: str) -> int:
    """Quick Neo4j node count — returns 0 if unreachable."""
    try:
        from src.graph.neo4j_client import Neo4jClient
        client = Neo4jClient()
        rows = client.run(f"MATCH (n:{label}) RETURN count(n) AS c")
        client.close()
        return rows[0]["c"] if rows else 0
    except Exception:
        return 0


def run_module1(force: bool = False):
    if not force and _neo4j_count("Technique") > 100:
        print("[M1] MITRE graph already imported — skipping. Use --force-reimport to override.")
        return None
    from src.module1_mitre.pipeline import MitreGraphPipeline
    pipeline = MitreGraphPipeline()
    try:
        stats = pipeline.run()
        return stats
    finally:
        pipeline.close()


def run_module2(file_paths: list[str], reports_dir: str | None = None, force: bool = False):
    if not force and not file_paths and not reports_dir:
        print("[M2] No report files specified. Use --report-files or --reports-dir")
        return []
    if not force and _neo4j_count("IntrusionSet") > 0 and not file_paths and not reports_dir:
        print("[M2] Report graph already imported — skipping.")
        return []
    from src.module2_report.pipeline import ReportGraphPipeline
    pipeline = ReportGraphPipeline()
    try:
        if reports_dir:
            graphs = pipeline.run_from_reports_dir(reports_dir)
        elif file_paths:
            graphs = pipeline.run(file_paths)
        else:
            return []
        return graphs
    finally:
        pipeline.close()


def _neo4j_rel_count(rel_type: str) -> int:
    """Quick Neo4j relationship count — returns 0 if unreachable."""
    try:
        from src.graph.neo4j_client import Neo4jClient
        client = Neo4jClient()
        rows = client.run(f"MATCH ()-[r:{rel_type}]->() RETURN count(r) AS c")
        client.close()
        return rows[0]["c"] if rows else 0
    except Exception:
        return 0


def run_module3(use_embeddings: bool = True, force: bool = False):
    if not force and _neo4j_rel_count("SAME_AS") > 0:
        print("[M3] Graph fusion already applied — skipping. Use --force-reimport to override.")
        return None
    from src.module3_mapping.pipeline import MappingPipeline
    pipeline = MappingPipeline(use_embeddings=use_embeddings)
    try:
        results = pipeline.run()
        return results
    finally:
        pipeline.close()


def run_module4_graphrag(setup: bool = False):
    from src.module4_retrieval.graphrag.pipeline import GraphRAGPipelineV2
    pipeline = GraphRAGPipelineV2()
    try:
        if setup:
            pipeline.setup(
                run_community_detection=True,
                run_summarization=True,
            )
        return pipeline
    except Exception as e:
        print(f"[M4-GraphRAG] Error: {e}")
        raise


def run_module4_gnn(train: bool = False, force_retrain: bool = False):
    from src.module4_retrieval.gnn.pipeline import GNNPipeline
    pipeline = GNNPipeline()
    if train or force_retrain:
        pipeline.train(force_retrain=force_retrain)
    return pipeline


def run_module5(
    run_mine1: bool = True,
    run_mine2: bool = True,
    run_judge: bool = True,
    judge_tiers: list[str] | None = None,
    output_path: str = "data/eval/results.json",
):
    from src.module5_eval.runner import EvaluationRunner
    runner = EvaluationRunner()
    try:
        results = runner.run_all(
            run_mine1=run_mine1,
            run_mine2=run_mine2,
            run_judge=run_judge,
            judge_tiers=judge_tiers,
        )
        runner.save_results(results, output_path)
        return results
    finally:
        runner.close()


def run_query(query: str, pipeline_type: str = "graphrag"):
    if pipeline_type == "graphrag":
        pipeline = run_module4_graphrag(setup=False)
        result = pipeline.query(query)
    elif pipeline_type == "gnn":
        pipeline = run_module4_gnn(train=False)
        result = pipeline.query(query)
    else:
        raise ValueError(f"Unknown pipeline type: {pipeline_type}")

    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print(f"{'='*60}")
    answer = result.get("answer", {})
    if isinstance(answer, dict):
        print(answer.get("response") or answer.get("answer_text") or str(answer))
    else:
        print(answer)
    conf = result.get("confidence", {})
    print(f"\nConfidence: {conf.get('overall', 0):.3f} ({conf.get('label', '')})")
    print(f"Latency: {result.get('latency_ms', 0)}ms")
    return result


def main():
    parser = argparse.ArgumentParser(description="CTI Knowledge Graph Pipeline")
    parser.add_argument("--module", default="all",
                        help="Module(s) to run: 1|2|3|4|5|all")
    parser.add_argument("--module4-mode", default="both",
                        choices=["graphrag", "gnn", "both"])
    parser.add_argument("--report-files", nargs="*", default=[])
    parser.add_argument("--reports-dir", default=None)
    parser.add_argument("--graphrag-setup", action="store_true")
    parser.add_argument("--gnn-train", action="store_true")
    parser.add_argument("--gnn-retrain", action="store_true")
    parser.add_argument("--force-reimport", action="store_true",
                        help="Force re-run M1/M2/M3 even if already imported")
    parser.add_argument("--eval-mine1", action="store_true")
    parser.add_argument("--eval-mine2", action="store_true")
    parser.add_argument("--eval-judge", action="store_true")
    parser.add_argument("--eval-tiers", nargs="*",
                        choices=["FACTUAL", "REASONING", "ANALYTICAL"])
    parser.add_argument("--query", default=None)
    parser.add_argument("--pipeline-type", default="graphrag",
                        choices=["graphrag", "gnn"])
    parser.add_argument("--save-eval", default="data/eval/results.json")

    args = parser.parse_args()

    # Expand glob patterns in report files
    report_files = []
    for pattern in (args.report_files or []):
        expanded = glob.glob(pattern)
        report_files.extend(expanded if expanded else [pattern])

    # If only --query is given (no explicit --module), skip all module execution
    explicit_module = "--module" in sys.argv
    if args.query and not explicit_module:
        run_query(args.query, pipeline_type=args.pipeline_type)
        return

    modules = args.module.split(",")
    run_all = "all" in modules

    print("\n" + "="*70)
    print("CTI KNOWLEDGE GRAPH PIPELINE")
    print("="*70)

    force = args.force_reimport

    # ── Module 1: MITRE ATT&CK Graph ─────────────────────────────────────────
    if run_all or "1" in modules:
        print("\n>>> Running Module 1: MITRE ATT&CK Graph...")
        run_module1(force=force)

    # ── Module 2: Threat Report Graph ────────────────────────────────────────
    if run_all or "2" in modules:
        print("\n>>> Running Module 2: Threat Report Graph...")
        run_module2(report_files, args.reports_dir, force=force)

    # ── Module 3: Graph Fusion ────────────────────────────────────────────────
    if run_all or "3" in modules:
        print("\n>>> Running Module 3: Graph Fusion & Mapping...")
        run_module3(force=force)

    # ── Module 4: Retrieval ───────────────────────────────────────────────────
    if run_all or "4" in modules:
        mode = args.module4_mode
        if mode in ("graphrag", "both"):
            print("\n>>> Running Module 4a: GraphRAG Pipeline...")
            graphrag_pipeline = run_module4_graphrag(setup=args.graphrag_setup or run_all)
        if mode in ("gnn", "both"):
            print("\n>>> Running Module 4b: GNN Pipeline...")
            gnn_pipeline = run_module4_gnn(
                train=args.gnn_train or run_all,
                force_retrain=args.gnn_retrain,
            )

    # ── Module 5: Evaluation ─────────────────────────────────────────────────
    if run_all or "5" in modules:
        print("\n>>> Running Module 5: Evaluation...")
        any_eval = args.eval_mine1 or args.eval_mine2 or args.eval_judge
        run_mine1 = args.eval_mine1 or run_all
        run_mine2 = args.eval_mine2 or run_all
        run_judge = args.eval_judge or run_all
        run_module5(
            run_mine1=run_mine1,
            run_mine2=run_mine2,
            run_judge=run_judge,
            judge_tiers=args.eval_tiers,
            output_path=args.save_eval,
        )

    # ── Single query mode ─────────────────────────────────────────────────────
    if args.query:
        print(f"\n>>> Running query: {args.query}")
        run_query(args.query, pipeline_type=args.pipeline_type)


if __name__ == "__main__":
    main()

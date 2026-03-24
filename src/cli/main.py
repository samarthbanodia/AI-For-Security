"""
CLI for GraphRAG Cybersecurity Pipeline.
Run with: python -m src.cli.main <command> [args]

Commands:
  query <question>         Run a threat intelligence query
  ingest-report <file>     Ingest a new threat report
  audit [--n N]            Show recent audit log entries
  stats                    Show system statistics
"""
import sys
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.spinner import Spinner
from rich.live import Live
from rich import print as rprint

app = typer.Typer(help="GraphRAG Cybersecurity Threat Intelligence CLI")
console = Console()


@app.command("query")
def query_cmd(
    question: str = typer.Argument(..., help="Analyst question in natural language"),
):
    """Run a threat intelligence query against the GraphRAG pipeline."""
    from src.generation.pipeline import GraphRAGPipeline

    console.print(f"\n[bold cyan]Query:[/bold cyan] {question}\n")

    with console.status("[bold green]Running GraphRAG pipeline...[/bold green]"):
        pipeline = GraphRAGPipeline()
        result = pipeline.query(question)

    answer = result.get("answer", {})
    confidence = result.get("confidence", {})

    # Summary Panel
    summary = answer.get("summary", "No summary available")
    conf_label = confidence.get("label", "UNKNOWN")
    conf_score = confidence.get("overall", 0.0)
    conf_color = "green" if conf_score >= 0.65 else "yellow" if conf_score >= 0.45 else "red"

    console.print(Panel(
        f"{summary}\n\n[{conf_color}]Confidence: {conf_score:.3f} ({conf_label})[/{conf_color}]",
        title="[bold]ANSWER SUMMARY[/bold]",
        border_style="blue",
    ))

    # Key Findings Table
    findings = answer.get("key_findings", [])
    if findings:
        table = Table(title="KEY FINDINGS", show_lines=True)
        table.add_column("Finding", style="white", max_width=60)
        table.add_column("Source", style="cyan", max_width=20)
        table.add_column("Verified", style="green")
        for f in findings:
            verified = "Y" if f.get("verified") else "N"
            table.add_row(f.get("finding", ""), f.get("source", ""), verified)
        console.print(table)

    # TTP Analysis Table
    ttps = answer.get("ttp_analysis", [])
    if ttps:
        table = Table(title="TTP ANALYSIS", show_lines=True)
        table.add_column("Technique ID", style="yellow", max_width=12)
        table.add_column("Name", style="white", max_width=30)
        table.add_column("Tactic", style="cyan", max_width=20)
        table.add_column("Actors", style="magenta", max_width=25)
        table.add_column("Source", style="dim", max_width=15)
        for t in ttps:
            actors = ", ".join(t.get("actors_using", []))
            table.add_row(
                t.get("technique_id", ""),
                t.get("name", ""),
                t.get("tactic", ""),
                actors,
                t.get("source", ""),
            )
        console.print(table)

    # Attribution Panel
    attribution = answer.get("attribution", {})
    if attribution:
        primary = attribution.get("primary_actor", "Unknown")
        reasoning = attribution.get("reasoning", "")
        alts = attribution.get("alternative_actors", [])
        alt_text = "\n".join([f"• {a['name']}: {a['reasoning']}" for a in alts]) if alts else "None"
        console.print(Panel(
            f"[bold]Primary Actor:[/bold] {primary}\n"
            f"[bold]Reasoning:[/bold] {reasoning}\n\n"
            f"[bold]Alternative Actors:[/bold]\n{alt_text}",
            title="[bold]ATTRIBUTION[/bold]",
            border_style="yellow",
        ))

    # Mitigations Table
    mitigations = answer.get("mitigations", [])
    if mitigations:
        table = Table(title="MITIGATIONS", show_lines=True)
        table.add_column("MITRE ID", style="yellow", max_width=10)
        table.add_column("Name", style="white", max_width=35)
        table.add_column("Priority", style="red", max_width=10)
        table.add_column("Rationale", style="dim", max_width=40)
        for m in mitigations:
            priority = m.get("priority", "medium")
            priority_color = "red" if priority == "critical" else "yellow" if priority == "high" else "white"
            table.add_row(
                m.get("mitre_id", ""),
                m.get("name", ""),
                f"[{priority_color}]{priority}[/{priority_color}]",
                m.get("rationale", ""),
            )
        console.print(table)

    # Confidence Breakdown
    per_claim = confidence.get("per_claim", [])
    if per_claim:
        table = Table(title="CONFIDENCE BREAKDOWN", show_lines=True)
        table.add_column("Claim ID", style="dim", max_width=12)
        table.add_column("Score", style="cyan", max_width=8)
        table.add_column("Label", style="green", max_width=12)
        table.add_column("SrcQuality", style="dim", max_width=10)
        table.add_column("MITREAlign", style="dim", max_width=10)
        for c in per_claim[:10]:
            comps = c.get("components", {})
            table.add_row(
                c.get("claim_id", ""),
                f"{c.get('overall_score', 0):.3f}",
                c.get("label", ""),
                f"{comps.get('src_quality', 0):.2f}",
                f"{comps.get('mitre_align', 0):.2f}",
            )
        console.print(table)

    # Footer
    run_id = result.get("run_id", "?")
    latency = result.get("latency_ms", 0)
    meta = result.get("retrieval_metadata", {})
    console.print(
        f"\n[dim]run_id: {run_id} | latency: {latency}ms | "
        f"channels: sparse={meta.get('sparse_count', 0)} "
        f"dense={meta.get('dense_count', 0)} "
        f"graph={meta.get('graph_count', 0)} | "
        f"query_type: {meta.get('query_type', 'unknown')}[/dim]"
    )


@app.command("ingest-report")
def ingest_report_cmd(
    filepath: str = typer.Argument(..., help="Path to threat report file (.pdf, .txt, .html)"),
):
    """Ingest a new threat report through the full NLP pipeline."""
    import subprocess, sys
    console.print(f"[bold cyan]Ingesting report:[/bold cyan] {filepath}\n")

    with console.status("[bold green]Running ingestion pipeline...[/bold green]"):
        # Phase 2: NLP extraction
        result = subprocess.run(
            [sys.executable, "-m", "src.ingest.run_report", filepath],
            capture_output=False,
        )

    if result.returncode != 0:
        console.print("[red]Report ingestion failed. Check logs above.[/red]")
        raise typer.Exit(1)

    console.print("\n[bold cyan]Indexing into Pinecone + Neo4j...[/bold cyan]")

    with console.status("[bold green]Importing to graph and vector store...[/bold green]"):
        # Phase 3: Graph import
        subprocess.run([sys.executable, "-m", "src.graph.run_graph_import"])
        # Phase 4: Vector indexing
        subprocess.run([sys.executable, "-m", "src.vectorstore.run_indexing"])

    console.print("[bold green]Report ingested successfully![/bold green]")


@app.command("audit")
def audit_cmd(
    n: int = typer.Option(10, "--n", "-n", help="Number of recent runs to show"),
):
    """Show recent pipeline audit log entries."""
    from src.audit.logger import AuditLogger

    logger = AuditLogger()
    records = logger.get_recent(n)

    if not records:
        console.print("[yellow]No audit records found.[/yellow]")
        return

    table = Table(title=f"Recent {n} Pipeline Runs", show_lines=True)
    table.add_column("run_id", style="dim", max_width=10)
    table.add_column("timestamp", style="dim", max_width=22)
    table.add_column("query", style="white", max_width=40)
    table.add_column("query_type", style="cyan", max_width=12)
    table.add_column("confidence", style="green", max_width=12)
    table.add_column("latency_ms", style="yellow", max_width=10)

    for r in records:
        table.add_row(
            r.get("run_id", ""),
            r.get("timestamp", "")[:19],
            (r.get("query", ""))[:40],
            r.get("query_type", ""),
            f"{r.get('confidence_overall', 0):.3f} ({r.get('confidence_label', '')})",
            str(r.get("latency_ms", "")),
        )

    console.print(table)


@app.command("stats")
def stats_cmd():
    """Show system statistics: Neo4j nodes, Pinecone vectors, audit summary."""
    from src.graph.neo4j_client import Neo4jClient
    from src.vectorstore.pinecone_client import PineconeClient
    from src.audit.logger import AuditLogger

    console.print("[bold]System Statistics[/bold]\n")

    # Neo4j stats
    try:
        client = Neo4jClient()
        stats = client.run(
            "MATCH (n) RETURN labels(n)[0] as label, count(*) as count ORDER BY count DESC"
        )
        table = Table(title="Neo4j Graph", show_lines=True)
        table.add_column("Node Type", style="cyan")
        table.add_column("Count", style="white", justify="right")
        total = 0
        for row in stats:
            if row["label"]:
                table.add_row(row["label"], str(row["count"]))
                total += row["count"]
        table.add_row("[bold]TOTAL[/bold]", f"[bold]{total}[/bold]")
        console.print(table)
        client.close()
    except Exception as e:
        console.print(f"[red]Neo4j unavailable: {e}[/red]")

    # Pinecone stats
    try:
        pc = PineconeClient()
        pc.create_index_if_not_exists()
        stats = pc.index.describe_index_stats()
        console.print(Panel(
            f"Index: {pc.index_name}\nTotal vectors: {stats.total_vector_count}",
            title="Pinecone Vector Store",
        ))
    except Exception as e:
        console.print(f"[red]Pinecone unavailable: {e}[/red]")

    # Audit stats
    try:
        logger = AuditLogger()
        records = logger.get_recent(1000)
        if records:
            avg_conf = sum(r.get("confidence_overall", 0) for r in records) / len(records)
            avg_latency = sum(r.get("latency_ms", 0) for r in records) / len(records)
            console.print(Panel(
                f"Total runs: {len(records)}\n"
                f"Avg confidence: {avg_conf:.3f}\n"
                f"Avg latency: {avg_latency:.0f}ms",
                title="Audit Log",
            ))
    except Exception as e:
        console.print(f"[red]Audit log unavailable: {e}[/red]")


if __name__ == "__main__":
    app()

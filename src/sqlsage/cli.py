"""
SQLSage Command-Line Interface.
"""
from __future__ import annotations

import json
from pathlib import Path

import click

from sqlsage.agent.pipeline import SQLSagePipeline
from sqlsage.eval.benchmark import run_evaluation_benchmark
from sqlsage.schema_graph.graph import build_carelake_schema_graph


@click.group()
def cli() -> None:
    """SQLSage NL-to-SQL Platform CLI."""


@cli.command()
@click.argument("query")
@click.option("--llm", is_flag=True, help="Use OpenAI-compatible LLM if OPENAI_API_KEY is set.")
def translate(query: str, llm: bool) -> None:
    """Translate a natural language question into validated, executable DuckDB SQL."""
    pipeline = SQLSagePipeline(use_llm=llm)
    res = pipeline.translate(query)

    click.echo(f"Input: {query}")
    click.echo(f"Steiner Subgraph: {res.steiner_tables}")
    if res.compression_stats:
        click.echo(
            f"Prompt Compression: {res.compression_stats['full_tokens']} -> "
            f"{res.compression_stats['pruned_tokens']} tokens "
            f"(-{res.compression_stats['compression_pct']}%)"
        )
    click.echo(f"Generated SQL: {res.sql}")
    status_str = f"VERIFIED [OK] ({len(res.rows)} rows)" if res.ok else f"FAILED: {res.error}"
    click.echo(f"Execution Sandbox: {status_str}")
    if res.ok and res.rows:
        click.echo(f"Columns: {res.columns}")
        for row in res.rows[:5]:
            click.echo(f"  {row}")


@cli.command()
def status() -> None:
    """Display SQLSage engine status and CareLake catalog inventory."""
    sg = build_carelake_schema_graph()
    qa_path = Path("data/carelake_qa_dataset.json")
    if not qa_path.exists():
        qa_path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "carelake_qa_dataset.json"
    count = len(json.loads(qa_path.read_text(encoding="utf-8"))) if qa_path.exists() else 0

    click.echo("==================================================")
    click.echo("   SQLSage Neuro-Symbolic NL-to-SQL Engine       ")
    click.echo("==================================================")
    click.echo(f"Catalog Tables: {len(sg.tables)} tables in NetworkX join graph")
    click.echo("Schema Linker:  64-perm Banded MinHash LSH + Clinical Codebook")
    click.echo("Grammar Mask:   SQLGlot AST Schema & CTE Validator")
    click.echo("Sandbox Engine: Read-Only DuckDB Execution & Iterative Repair")
    click.echo(f"QA Benchmark:   CareLake-QA ({count} queries) — run 'sqlsage bench' to measure")
    click.echo("==================================================")


@cli.command()
@click.option("--tables", default="encounters,conditions", help="Comma-separated tables to connect")
def graph(tables: str) -> None:
    """Compute minimum Steiner tree connecting join path between schema tables."""
    sg = build_carelake_schema_graph()
    target = [t.strip() for t in tables.split(",") if t.strip()]
    try:
        valid = sg.validate_tables(target)
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        raise SystemExit(1) from exc

    sub = sg.extract_connecting_subgraph(valid)
    stats = sg.measure_compression(valid)
    click.echo(f"Input Tables: {valid}")
    click.echo(f"Steiner Tree Subgraph (Connecting Path): {sub}")
    click.echo(
        f"Compression: {stats['full_tokens']} -> {stats['pruned_tokens']} tokens "
        f"(-{stats['compression_pct']}%)"
    )


@cli.command()
@click.option("--llm", is_flag=True, help="Evaluate with OpenAI-compatible LLM if OPENAI_API_KEY is set.")
def bench(llm: bool) -> None:
    """Run blind evaluation accuracy benchmark on CareLake-QA."""
    run_evaluation_benchmark(use_llm=llm)


if __name__ == "__main__":
    cli()

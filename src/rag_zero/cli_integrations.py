"""Comandos de integração: MCP, exportação e avaliação de retriever externo."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from rag_zero.evals.golden import load_golden
from rag_zero.evals.portable import evaluate_retriever, load_retriever, save_jsonl


def register(app: typer.Typer, evals_app: typer.Typer, console: Console) -> None:
    @app.command("mcp")
    def mcp_command() -> None:
        """Inicia o servidor MCP (stdio) para agentes."""
        try:
            from rag_zero.mcp_server import main as run_mcp
        except ImportError as exc:
            console.print(
                "[red]Servidor MCP indisponível. Instale com "
                "`uv sync --extra mcp`.[/red]"
            )
            raise typer.Exit(code=1) from exc
        run_mcp()

    @evals_app.command("export")
    def evals_export(
        golden: str = typer.Option("evals/golden_set.yaml", help="Golden set YAML."),
        out: str = typer.Option("evals/golden_set.jsonl", help="Arquivo JSONL de saída."),
        format: str = typer.Option("jsonl", help="Formato de exportação (jsonl)."),
    ) -> None:
        """Exporta o golden set no formato neutro (uma linha por item)."""
        if format != "jsonl":
            raise typer.BadParameter("format suportado: jsonl")
        items = load_golden(golden)
        path = save_jsonl(items, out)
        console.print(f"[green]{len(items)} itens exportados para {path}[/green]")

    @evals_app.command("run-external")
    def evals_run_external(
        retriever: str = typer.Option(
            ...,
            "--retriever",
            help="Especificação module:attr (instância ou classe sem argumentos).",
        ),
        golden: str = typer.Option("evals/golden_set.yaml", help="Golden set YAML."),
        k: int = typer.Option(10, help="Profundidade de avaliação."),
        out: str = typer.Option("evals/results", help="Diretório de resultados."),
    ) -> None:
        """Avalia um retriever externo (LlamaIndex, Haystack, HTTP etc.)."""
        items = load_golden(golden)
        instance = load_retriever(retriever)
        report = evaluate_retriever(instance, items, k=k)

        table = Table(title=f"Retriever externo · k={k}")
        table.add_column("retriever")
        table.add_column(f"recall@{k}", justify="right")
        table.add_column(f"MRR@{k}", justify="right")
        table.add_column("recusa", justify="right")
        table.add_column("itens", justify="right")
        metrics = report.metrics
        recall = metrics[f"recall@{k}"] or 0
        mrr = metrics[f"mrr@{k}"] or 0
        refusal = metrics["refusal_accuracy"] or 0
        table.add_row(
            retriever,
            f"{recall:.3f}",
            f"{mrr:.3f}",
            f"{refusal:.3f}",
            str(report.counts["items"]),
        )
        console.print(table)

        out_path = Path(out)
        out_path.mkdir(parents=True, exist_ok=True)
        path = out_path / "latest_external.json"
        path.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        console.print(f"[green]Resultados salvos em {path}[/green]")

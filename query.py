#!/usr/bin/env python
"""
query.py
─────────
CLI entry point for querying the ClinicalRAG pipeline.

Usage:
    python query.py "What is the treatment for pemphigus vulgaris?"
    python query.py --provider voyage "Describe SJS vs TEN"
    python query.py --provider bge_m3 --interactive
    python query.py --list-providers
"""

import argparse

from rich.console  import Console
from rich.markdown import Markdown
from rich.panel    import Panel
from rich.rule     import Rule
from rich.table    import Table

import config.settings as cfg
from embeddings.providers      import EmbeddingProvider
from ingestion.indexer         import list_indexed_providers
from pipeline.rag_pipeline     import ClinicalRAGPipeline, LLMProvider

console = Console()


def print_response(response):
    console.print(Rule(
        f"[bold cyan]Answer[/bold cyan]  "
        f"[dim](embed: {response.embedding_provider} · llm: {response.llm_provider})[/dim]"
    ))
    console.print(Markdown(response.answer))
    console.print(Rule("[dim]Sources[/dim]"))
    for src in response.sources:
        console.print(f"  [dim]•[/dim] {src}")
    console.print(
        f"\n[dim]Retrieved {response.retrieval_count} candidates → "
        f"reranked to {response.reranked_count}[/dim]"
    )


def interactive_mode(pipeline: ClinicalRAGPipeline):
    console.print(
        Panel.fit(
            f"[bold cyan]ClinicalRAG Interactive Mode[/bold cyan]\n"
            f"Embedding provider: [cyan]{pipeline.embedding_provider.value}[/cyan]\n\n"
            "Type your clinical question and press Enter.\n"
            "Type [bold]exit[/bold] or [bold]quit[/bold] to stop.",
        )
    )
    while True:
        try:
            question = console.input("\n[bold green]Question »[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break
        if question.lower() in {"exit", "quit", "q"}:
            console.print("[dim]Goodbye![/dim]")
            break
        if not question:
            continue
        with console.status("[bold]Thinking…[/bold]"):
            response = pipeline.query(question)
        print_response(response)


def main():
    parser = argparse.ArgumentParser(
        description="Query the ClinicalRAG clinical physician assistant pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python query.py "What is Wickham striae?"
  python query.py --provider voyage "Describe pemphigus vulgaris treatment"
  python query.py --provider bge_m3 --interactive
  python query.py --list-providers
        """,
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to ask (omit for interactive mode)",
    )
    parser.add_argument(
        "--provider", "-p",
        type=str,
        default=None,
        choices=[e.value for e in EmbeddingProvider],
        help=(
            "Which indexed embedding provider to query. "
            f"Defaults to EMBEDDING_PROVIDER in .env (currently: {cfg.EMBEDDING_PROVIDER})"
        ),
    )
    parser.add_argument(
        "--llm", "-l",
        type=str,
        default=None,
        choices=[e.value for e in LLMProvider],
        help=(
            "Which LLM to use for answering. "
            f"Defaults to LLM_PROVIDER in .env (currently: {cfg.LLM_PROVIDER})"
        ),
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Launch an interactive REPL session",
    )
    parser.add_argument(
        "--list-providers",
        action="store_true",
        help="Show which providers have been indexed and exit.",
    )
    args = parser.parse_args()

    if args.list_providers:
        indexed = list_indexed_providers()
        table   = Table(title="Indexed Embedding Providers")
        table.add_column("Provider", style="cyan")
        table.add_column("Collection", style="dim")
        table.add_column("Status")
        for p in EmbeddingProvider:
            is_indexed = p.value in indexed
            table.add_row(
                p.value,
                cfg.collection_name_for(p.value),
                "[green]✓ indexed[/green]" if is_indexed else "[dim]not indexed[/dim]",
            )
        console.print(table)
        return

    cfg.validate(provider=args.provider or cfg.EMBEDDING_PROVIDER)

    pipeline = ClinicalRAGPipeline.from_existing_index(
        provider=args.provider,
        llm_provider=args.llm,
    )

    if args.interactive or not args.question:
        interactive_mode(pipeline)
    else:
        with console.status("[bold]Thinking…[/bold]"):
            response = pipeline.query(args.question)
        print_response(response)


if __name__ == "__main__":
    main()

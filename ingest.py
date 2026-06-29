#!/usr/bin/env python
"""
ingest.py
──────────
CLI entry point for the ingestion pipeline.

Run:
    python ingest.py                                   # use provider from .env
    python ingest.py --provider bge_m3                 # explicit provider
    python ingest.py --provider voyage                 # Voyage AI
    python ingest.py --provider gemini                 # Gemini (watch for 429s)
    python ingest.py --provider bge_m3 --reset         # wipe & re-ingest
    python ingest.py --pdf data/pdfs/fitzpatrick.pdf   # single file
    python ingest.py --parser fitz_hybrid              # default: local, multi-column + heading hierarchy
    python ingest.py --parser pymupdf4llm              # local, flat markdown only
    python ingest.py --parser llamaparse               # cloud parser (needs LLAMA_PARSE_API_KEY)

Steps:
  1. Validate config / env for chosen provider
  2. Parse PDFs (pymupdf4llm by default, or llamaparse)
  3. Chunk into TextNodes
  4. Embed with chosen provider
  5. Persist to provider-scoped ChromaDB collection
  6. Stamp collection with provider name for auto-detection
"""

import argparse
import time
from pathlib import Path

from rich.console import Console
from rich.panel   import Panel
from rich.rule    import Rule
from rich.table   import Table

import config.settings as cfg
from embeddings.providers  import EmbeddingProvider
from ingestion.parser      import parse_all_pdfs, parse_pdf, DEFAULT_PARSER, ParserBackend
from ingestion.chunker     import chunk_documents
from ingestion.indexer     import build_index, get_chroma_client, list_indexed_providers

console = Console()


def reset_collection(provider: EmbeddingProvider):
    """Delete the provider-scoped ChromaDB collection."""
    client = get_chroma_client()
    name   = cfg.collection_name_for(provider.value)
    try:
        client.delete_collection(name)
        console.print(f"[yellow]⚠ Deleted collection:[/yellow] {name}")
    except Exception:
        console.print(f"[dim]Collection {name} did not exist — nothing to delete.[/dim]")


def print_status():
    """Show which providers are already indexed."""
    indexed = list_indexed_providers()
    if not indexed:
        console.print("[dim]No providers indexed yet.[/dim]")
        return
    table = Table(title="Already Indexed", show_header=True)
    table.add_column("Provider", style="cyan")
    table.add_column("Collection", style="dim")
    for p in indexed:
        table.add_row(p, cfg.collection_name_for(p))
    console.print(table)


def main():
    parser = argparse.ArgumentParser(
        description="Ingest dermatology PDFs into the DermRAG vector store.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ingest.py --provider bge_m3          # recommended default
  python ingest.py --provider voyage          # highest quality
  python ingest.py --provider gemini          # Google (rate-limit prone)
  python ingest.py --provider bge_m3 --reset  # re-ingest from scratch
  python ingest.py --status                   # show indexed providers
        """,
    )
    parser.add_argument(
        "--provider", "-p",
        type=str,
        default=None,
        choices=[e.value for e in EmbeddingProvider],
        help=(
            "Embedding provider to use. "
            f"Defaults to EMBEDDING_PROVIDER in .env (currently: {cfg.EMBEDDING_PROVIDER})"
        ),
    )
    parser.add_argument(
        "--parser",
        type=str,
        default=None,
        choices=["fitz_hybrid", "pymupdf4llm", "llamaparse"],
        help=(
            "PDF parsing backend. "
            f"Defaults to PARSER in .env (currently: {DEFAULT_PARSER}). "
            "'fitz_hybrid' is local/free with full heading hierarchy (default); "
            "'pymupdf4llm' is local/free with flat markdown only; "
            "'llamaparse' requires LLAMA_PARSE_API_KEY."
        ),
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="Ingest a single PDF instead of all files in data/pdfs/. Safe to re-run — already-indexed files are skipped.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Wipe the provider's existing collection before ingesting.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show which providers are already indexed and exit.",
    )
    args = parser.parse_args()

    console.print(Panel.fit("[bold cyan]DermRAG Ingestion Pipeline[/bold cyan]"))

    if args.status:
        print_status()
        return

    # Resolve provider
    provider_str = args.provider or cfg.EMBEDDING_PROVIDER
    provider     = EmbeddingProvider.from_str(provider_str)

    # Resolve parser backend
    parser_backend: ParserBackend = args.parser or DEFAULT_PARSER  # type: ignore[assignment]

    console.print(
        f"[bold]Provider:[/bold] [cyan]{provider.value}[/cyan]  |  "
        f"[bold]Collection:[/bold] [cyan]{cfg.collection_name_for(provider.value)}[/cyan]  |  "
        f"[bold]Parser:[/bold] [cyan]{parser_backend}[/cyan]"
    )

    # Validate env for this provider (LlamaParse key only required when using it)
    cfg.validate(provider=provider.value, parser=parser_backend)

    # Optionally reset
    if args.reset:
        reset_collection(provider)

    # ── Step 1: Parse ─────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    console.print(Rule("[bold]Step 1 / 3 — Parsing PDFs[/bold]"))

    if args.pdf:
        documents = parse_pdf(args.pdf.resolve(), backend=parser_backend)
    else:
        documents = parse_all_pdfs(backend=parser_backend)

    # ── Step 2: Chunk ─────────────────────────────────────────────────────────
    console.print(Rule("[bold]Step 2 / 3 — Chunking[/bold]"))
    nodes = chunk_documents(documents)

    # ── Step 3: Embed + store ─────────────────────────────────────────────────
    console.print(Rule(f"[bold]Step 3 / 3 — Embedding & Indexing ({provider.value})[/bold]"))
    build_index(nodes, provider=provider)

    elapsed = time.perf_counter() - t0
    console.print(
        Panel.fit(
            f"[bold green]✅ Ingestion complete[/bold green]\n"
            f"  Parser     : [cyan]{parser_backend}[/cyan]\n"
            f"  Provider   : [cyan]{provider.value}[/cyan]\n"
            f"  Collection : [cyan]{cfg.collection_name_for(provider.value)}[/cyan]\n"
            f"  Documents  : {len(documents)}\n"
            f"  Nodes      : {len(nodes)} (duplicates skipped automatically)\n"
            f"  Time       : {elapsed:.1f}s\n\n"
            f"[dim]Query with:  python query.py --provider {provider.value} \"...\"\n"
            f"UI with:     streamlit run ui/app.py[/dim]",
            title="Summary",
        )
    )


if __name__ == "__main__":
    main()

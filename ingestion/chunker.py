"""
ingestion/chunker.py
─────────────────────
Converts raw LlamaParse Documents into smaller, overlapping
TextNodes optimised for dermatology board content.

Strategy
────────
1. SentenceSplitter  — respects sentence boundaries (better for Q&A)
2. Metadata injection — each node carries chapter/source info
3. Node relationships — prev/next links preserved by LlamaIndex

Why sentence-aware splitting?
  Board exam answers often hinge on a single sentence
  ("Wickham striae are pathognomonic for lichen planus").
  Sentence-boundary splitting keeps these intact rather than
  cutting mid-fact like naive token chunkers do.
"""

from __future__ import annotations

from typing import List

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from rich.console import Console

import config.settings as cfg

console = Console()


def build_splitter() -> SentenceSplitter:
    """Return a configured SentenceSplitter."""
    return SentenceSplitter(
        chunk_size=cfg.CHUNK_SIZE,
        chunk_overlap=cfg.CHUNK_OVERLAP,
        # Keep paragraph separators so we don't break tables/lists mid-row
        paragraph_separator="\n\n",
    )


def chunk_documents(documents: List[Document]) -> List[TextNode]:
    """
    Split a list of Documents into TextNodes.

    Each node inherits:
        - All metadata from its parent Document
        - An auto-generated node_id (UUID)
        - Prev/next relationships for context window expansion
    """
    splitter = build_splitter()

    console.print(
        f"\n[bold]✂️  Chunking {len(documents)} documents[/bold] "
        f"(chunk_size={cfg.CHUNK_SIZE}, overlap={cfg.CHUNK_OVERLAP}) …"
    )

    nodes: List[TextNode] = splitter.get_nodes_from_documents(
        documents,
        show_progress=True,
    )

    # --- post-process: add a human-readable display label --------------------
    for node in nodes:
        source    = node.metadata.get("file_name", "unknown")
        page      = node.metadata.get("page_label", "?")
        node.metadata["display_source"] = f"{source} — p.{page}"

    console.print(
        f"[bold green]✓ Chunking complete:[/bold green] "
        f"{len(nodes)} nodes created from {len(documents)} pages"
    )
    return nodes

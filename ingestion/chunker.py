"""
ingestion/chunker.py
─────────────────────
Converts parsed Documents into smaller TextNodes, preserving the full
heading hierarchy in metadata on every node.

Two paths depending on the parser backend that produced the Documents:

  fitz (default)
    The parser already stamped heading_h1..hN / heading_path / section_title
    onto each Document. The chunker just sub-splits oversized sections with
    SentenceSplitter and re-stamps the metadata on every child node.

  llamaparse / pymupdf4llm
    Documents arrive as raw markdown with ## / ### etc. but no heading
    metadata. The chunker walks the markdown line-by-line, maintains a
    breadcrumb stack, splits into logical sections, then runs SentenceSplitter
    on each section — stamping the breadcrumb onto every resulting node.

Metadata on every node
───────────────────────
    heading_h1 .. heading_hN  — individual heading levels
                                (N = MAX_HEADING_LEVELS from parser.py)
    heading_path              — "H1 > H2 > ... > HN" breadcrumb string
    section_title             — the immediate (closest) heading
    file_name, page_label, source, parser  — from the parent Document
    display_source            — human-readable "filename — p.N"
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple
from pathlib import Path 

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from rich.console import Console

import config.settings as cfg
from ingestion.parser import MAX_HEADING_LEVELS

console = Console()

# ATX markdown heading: # H1  ## H2  ### H3 ...
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)")


# ── Markdown breadcrumb (for llamaparse / pymupdf4llm) ────────────────────────

def _empty_headings() -> Dict[int, str]:
    return {i: "" for i in range(1, MAX_HEADING_LEVELS + 1)}


def _make_crumb_meta(headings: Dict[int, str]) -> Dict[str, str]:
    parts = [headings[i] for i in range(1, MAX_HEADING_LEVELS + 1) if headings[i]]
    meta = {}
    # meta = {f"heading_h{i}": headings[i] for i in range(1, MAX_HEADING_LEVELS + 1)}
    meta["heading_path"]   = " > ".join(parts)
    # meta["section_title"]  = parts[-1] if parts else ""
    return meta


def _split_markdown_into_sections(doc: Document) -> List[Tuple[str, Dict[str, str]]]:
    """
    Walk markdown text line-by-line, splitting on ATX headings.
    Returns a list of (section_text, crumb_metadata) tuples.

    Markdown heading depth (number of #) is mapped to h1..hN.
    Headings deeper than MAX_HEADING_LEVELS are clamped to hN.
    """
    headings = _empty_headings()
    sections: List[Tuple[str, Dict[str, str]]] = []
    current_lines: List[str] = []
    current_crumb = _make_crumb_meta(headings)

    def _flush():
        text = "\n".join(current_lines).strip()
        if text:
            sections.append((text, dict(current_crumb)))

    for line in doc.text.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            _flush()
            current_lines = []
            level = min(len(m.group(1)), MAX_HEADING_LEVELS)
            title = m.group(2).strip().strip("*_")
            headings[level] = title
            # Clear deeper levels
            for deeper in range(level + 1, MAX_HEADING_LEVELS + 1):
                headings[deeper] = ""
            current_crumb = _make_crumb_meta(headings)
            current_lines.append(line)
        else:
            current_lines.append(line)

    _flush()
    return sections


# ── Main chunking function ─────────────────────────────────────────────────────

def build_splitter() -> SentenceSplitter:
    return SentenceSplitter(
        chunk_size=cfg.CHUNK_SIZE,
        chunk_overlap=cfg.CHUNK_OVERLAP,
        paragraph_separator="\n\n",
    )


def _stamp(node: TextNode) -> None:
    node.metadata.pop("parser", None)
    
    source = node.metadata.get("file_path", "")
    page   = node.metadata.get("page_label", "?")
    node.metadata["display_source"] = f"{Path(source).stem} — p.{page}"


def chunk_documents(documents: List[Document]) -> List[TextNode]:
    """
    Split Documents into TextNodes with full heading hierarchy metadata.
    Handles both fitz (pre-stamped) and markdown-based (llamaparse/pymupdf4llm)
    documents transparently.
    """
    splitter = build_splitter()

    console.print(
        f"\n[bold]✂️  Chunking {len(documents)} documents[/bold] "
        f"(chunk_size={cfg.CHUNK_SIZE}, overlap={cfg.CHUNK_OVERLAP}, "
        f"max_heading_levels={MAX_HEADING_LEVELS}) …"
    )

    nodes: List[TextNode] = []

    for doc in documents:
        parser_backend = doc.metadata.get("parser", "fitz_hybrid")

        if parser_backend == "fitz_hybrid":
            # ── Path A: headings already stamped by parser ─────────────────
            section_nodes = splitter.get_nodes_from_documents([doc], show_progress=False)
            for node in section_nodes:
                _stamp(node)
            nodes.extend(section_nodes)

        else:
            # ── Path B: parse markdown headings ourselves ───────────────────
            # (llamaparse / pymupdf4llm — headings are ## / ### in text)
            sections = _split_markdown_into_sections(doc)
            for section_text, crumb_meta in sections:
                temp_doc = Document(
                    text=section_text,
                    metadata={**doc.metadata, **crumb_meta},
                )
                section_nodes = splitter.get_nodes_from_documents(
                    [temp_doc], show_progress=False
                )
                for node in section_nodes:
                    _stamp(node, crumb_meta)
                nodes.extend(section_nodes)

    console.print(
        f"[bold green]✓ Chunking complete:[/bold green] "
        f"{len(nodes)} nodes from {len(documents)} documents"
    )
    return nodes

"""
ingestion/parser.py
────────────────────
Uses LlamaParse to convert dermatology textbook PDFs into
rich markdown Documents with metadata preserved.

LlamaParse handles:
  - Complex medical layouts (multi-column, sidebars)
  - Tables (drug dosages, differential diagnoses)
  - Figure captions
  - Headers / section hierarchy
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from llama_parse import LlamaParse
from llama_index.core import Document
from rich.console import Console
from rich.progress import track

import config.settings as cfg

console = Console()


def build_parser() -> LlamaParse:
    """Instantiate a LlamaParse client with dermatology-tuned instructions."""
    return LlamaParse(
        api_key=cfg.LLAMA_PARSE_API_KEY,
        result_type=cfg.LLAMA_PARSE_RESULT_TYPE,   # "markdown"
        language=cfg.LLAMA_PARSE_LANGUAGE,
        # Instruct the parser to preserve medical content
        system_prompt=(
            "This is a dermatology medical textbook used for board exam preparation. "
            "Preserve all tables (drug names, dosages, differential diagnoses, classifications). "
            "Keep numbered lists, bullet points, and section headings intact. "
            "Do not skip figure captions — they contain clinically relevant descriptions. "
            "Maintain the hierarchy of chapter → section → subsection."
        ),
        verbose=False,
    )


def parse_pdf(pdf_path: Path, parser: LlamaParse | None = None) -> List[Document]:
    """
    Parse a single PDF file into a list of LlamaIndex Documents.

    Each Document corresponds to one page and carries metadata:
        - file_name  : stem of the PDF
        - file_path  : full path string
        - page_label : page number (1-indexed)
    """
    parser = parser or build_parser()
    console.print(f"  [cyan]Parsing[/cyan] {pdf_path.name} …")

    documents: List[Document] = parser.load_data(str(pdf_path))

    # Enrich metadata on every document
    for i, doc in enumerate(documents):
        doc.metadata.update(
            {
                "file_name": pdf_path.stem,
                "file_path": str(pdf_path),
                "page_label": str(i + 1),
                "source": pdf_path.stem,   # used for citation display
            }
        )

    console.print(
        f"  [green]✓[/green] {pdf_path.name} → {len(documents)} pages parsed"
    )
    return documents


def parse_all_pdfs(pdf_dir: Path | None = None) -> List[Document]:
    """
    Parse every PDF found in pdf_dir (defaults to config PDF_DIR).

    Returns a flat list of all Documents across all files.
    """
    pdf_dir = pdf_dir or cfg.PDF_DIR
    pdf_files = sorted(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {pdf_dir}.\n"
            "Drop your dermatology textbook PDFs into data/pdfs/ and retry."
        )

    console.print(f"\n[bold]📄 Found {len(pdf_files)} PDF(s) to parse[/bold]")

    parser = build_parser()
    all_documents: List[Document] = []

    for pdf_path in pdf_files:
        docs = parse_pdf(pdf_path, parser=parser)
        all_documents.extend(docs)

    console.print(
        f"\n[bold green]✓ Parsing complete:[/bold green] "
        f"{len(all_documents)} total pages from {len(pdf_files)} file(s)"
    )
    return all_documents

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

# ingestion/parser.py  — add these imports
import tempfile, math
import fitz # pymupdf
from time import sleep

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
        verbose=False
    )


LARGE_FILE_THRESHOLD_MB = 50

def parse_pdf(pdf_path: Path, parser: LlamaParse | None = None) -> List[Document]:
    """
    Parse a single PDF file into a list of LlamaIndex Documents.

    Each Document corresponds to one page and carries metadata:
        - file_name  : stem of the PDF
        - file_path  : full path string
        - page_label : page number (1-indexed)
    """
    parser = parser or build_parser()
    size_mb = pdf_path.stat().st_size / (1024 * 1024)

    if size_mb > LARGE_FILE_THRESHOLD_MB:
        console.print(
            f"  [yellow]Large file ({size_mb:.0f} MB) — using batch upload[/yellow]"
        )
        return parse_pdf_in_batches(pdf_path, parser=parser)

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




BATCH_SIZE_PAGES = 500  # pages per upload;

def parse_pdf_in_batches(
    pdf_path: Path,
    parser: LlamaParse | None = None,
    batch_size: int = BATCH_SIZE_PAGES,
) -> List[Document]:
    """
    Split a large PDF into page-range batches, upload each one separately,
    then merge the results. Safe to retry per batch on network failure.
    """
    parser = parser or build_parser()

    with fitz.open(str(pdf_path)) as src:
        total_pages = src.page_count  # not len(src.pages)
        n_batches = math.ceil(total_pages / batch_size)

        console.print(
            f"  [cyan]Batch-parsing[/cyan] {pdf_path.name} "
            f"({total_pages} pages → {n_batches} batches of ≤ {batch_size} pages)"
        )

        all_docs: List[Document] = []
        page_offset = 0  # tracks real page number across batches

        for batch_idx in range(n_batches):
            start = batch_idx * batch_size
            end   = min(start + batch_size, total_pages)

            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            
            with fitz.open() as dst:
                dst.insert_pdf(src, from_page=start, to_page=end - 1)  # end is inclusive here
                dst.save(str(tmp_path)) 


            # Retry loop per batch
            max_retries = 5
            for attempt in range(1, max_retries + 1):
                try:
                    console.print(
                        f"    Batch {batch_idx+1}/{n_batches} "
                        f"(pages {start+1}–{end}) attempt {attempt}…"
                    )
                    batch_docs = parser.load_data(str(tmp_path))
                    
                    if not batch_docs:  # LlamaParse failed silently
                        raise ValueError("LlamaParse returned empty result")
                    
                    break
                except Exception as e:
                    if attempt == max_retries:
                        tmp_path.unlink(missing_ok=True)
                        raise RuntimeError(
                            f"Batch {batch_idx+1} failed after {max_retries} attempts: {e}"
                        ) from e
                    wait = 2 ** attempt
                    console.print(f"    [yellow]Retrying in {wait}s…[/yellow]")
                    sleep(wait)

            tmp_path.unlink(missing_ok=True)

            # Fix page numbers: LlamaParse labels pages 1…N within each batch
            for i, doc in enumerate(batch_docs):
                real_page = page_offset + i + 1
                doc.metadata.update({
                    "file_name":  pdf_path.stem,
                    "file_path":  str(pdf_path),
                    "page_label": str(real_page),
                    "source":     pdf_path.stem,
                })
            all_docs.extend(batch_docs)
            page_offset += len(batch_docs)

    console.print(
        f"  [green]✓[/green] {pdf_path.name} → {len(all_docs)} pages parsed "
        f"across {n_batches} batches"
    )
    return all_docs

"""
ingestion/parser.py
────────────────────
Supports two PDF parsing backends:

  • pymupdf4llm  (default) — local, free, fast. Converts PDFs to clean
                             markdown using PyMuPDF's layout engine.
                             No API key required.

  • llamaparse   (optional) — cloud-based, handles very complex layouts
                              (multi-column, dense tables, scanned pages).
                              Requires LLAMA_PARSE_API_KEY.

Select the backend via:
  - PARSER env var / .env:   PARSER=pymupdf4llm  (default)  |  PARSER=llamaparse
  - --parser CLI flag:        python ingest.py --parser llamaparse
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from time import sleep
from typing import List, Literal

import fitz  # pymupdf (already a dependency)
import pymupdf4llm
from llama_index.core import Document
from rich.console import Console
from rich.progress import track

import config.settings as cfg

console = Console()

# ── Types ─────────────────────────────────────────────────────────────────────

ParserBackend = Literal["pymupdf4llm", "llamaparse"]
DEFAULT_PARSER: ParserBackend = os.getenv("PARSER", "pymupdf4llm")  # type: ignore[assignment]


# ── pymupdf4llm backend ───────────────────────────────────────────────────────

def _parse_pdf_pymupdf4llm(pdf_path: Path) -> List[Document]:
    """
    Parse a PDF locally with pymupdf4llm.

    Returns one Document per page, each containing markdown text and metadata.
    """
    console.print(f"  [cyan]Parsing (pymupdf4llm)[/cyan] {pdf_path.name} …")

    # to_markdown returns a list of dicts when page_chunks=True:
    # [{"metadata": {..., "page": int}, "text": str}, ...]
    #
    # image_size_limit=0  — skip all image extraction (massive speedup on
    #                        image-heavy medical textbooks; text/tables unaffected)
    # graphics_limit=0    — don't attempt to render vector graphics per page;
    #                        prevents the "Image too small to scale!!" /
    #                        "Line cannot be recognized!!" crashes on bad pages
    #   use_ocr=False      — skip per-page OCR analysis (the main bottleneck:
    #                        ~5s/page without this). Bolognia has a proper text
    #                        layer so OCR adds nothing and costs everything.
    #   force_text=True    — always use the embedded text layer directly.
    #   write_images=False — don't extract image blobs to disk.
    #   embed_images=False — don't base64-encode images into the markdown.
    page_chunks = pymupdf4llm.to_markdown(
        str(pdf_path),
        page_chunks=True,
        show_progress=True,
        use_ocr=False,
        force_text=True,
        write_images=False,
        embed_images=False,
        image_size_limit=0,
        graphics_limit=0,
    )


    documents: List[Document] = []
    for chunk in page_chunks:
        page_num = chunk["metadata"].get("page", 0) + 1  # 0-indexed → 1-indexed
        doc = Document(
            text=chunk["text"],
            metadata={
                "file_name":  pdf_path.stem,
                "file_path":  str(pdf_path),
                "page_label": str(page_num),
                "source":     pdf_path.stem,
                "parser":     "pymupdf4llm",
            },
        )
        documents.append(doc)

    console.print(
        f"  [green]✓[/green] {pdf_path.name} → {len(documents)} pages parsed"
    )
    return documents


# ── LlamaParse backend ────────────────────────────────────────────────────────

LARGE_FILE_THRESHOLD_MB = 50
BATCH_SIZE_PAGES = 500


def _build_llamaparser():
    """Instantiate a LlamaParse client with dermatology-tuned instructions."""
    from llama_parse import LlamaParse  # lazy import — not required for pymupdf4llm

    return LlamaParse(
        api_key=cfg.LLAMA_PARSE_API_KEY,
        result_type=cfg.LLAMA_PARSE_RESULT_TYPE,  # "markdown"
        language=cfg.LLAMA_PARSE_LANGUAGE,
        system_prompt=(
            "This is a dermatology medical textbook used for board exam preparation. "
            "Preserve all tables (drug names, dosages, differential diagnoses, classifications). "
            "Keep numbered lists, bullet points, and section headings intact. "
            "Do not skip figure captions — they contain clinically relevant descriptions. "
            "Maintain the hierarchy of chapter → section → subsection."
        ),
        verbose=False,
    )


def _parse_pdf_llamaparse(pdf_path: Path) -> List[Document]:
    """Parse a single PDF with LlamaParse (cloud API)."""
    parser = _build_llamaparser()
    size_mb = pdf_path.stat().st_size / (1024 * 1024)

    if size_mb > LARGE_FILE_THRESHOLD_MB:
        console.print(
            f"  [yellow]Large file ({size_mb:.0f} MB) — using batch upload[/yellow]"
        )
        return _parse_pdf_llamaparse_batched(pdf_path, parser=parser)

    console.print(f"  [cyan]Parsing (llamaparse)[/cyan] {pdf_path.name} …")
    documents: List[Document] = parser.load_data(str(pdf_path))

    for i, doc in enumerate(documents):
        doc.metadata.update(
            {
                "file_name":  pdf_path.stem,
                "file_path":  str(pdf_path),
                "page_label": str(i + 1),
                "source":     pdf_path.stem,
                "parser":     "llamaparse",
            }
        )

    console.print(
        f"  [green]✓[/green] {pdf_path.name} → {len(documents)} pages parsed"
    )
    return documents


def _parse_pdf_llamaparse_batched(
    pdf_path: Path,
    parser=None,
    batch_size: int = BATCH_SIZE_PAGES,
) -> List[Document]:
    """
    Split a large PDF into page-range batches, upload each one separately,
    then merge the results.
    """
    if parser is None:
        parser = _build_llamaparser()

    with fitz.open(str(pdf_path)) as src:
        total_pages = src.page_count
        n_batches = math.ceil(total_pages / batch_size)

        console.print(
            f"  [cyan]Batch-parsing[/cyan] {pdf_path.name} "
            f"({total_pages} pages → {n_batches} batches of ≤ {batch_size} pages)"
        )

        all_docs: List[Document] = []
        page_offset = 0

        for batch_idx in range(n_batches):
            start = batch_idx * batch_size
            end = min(start + batch_size, total_pages)

            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp_path = Path(tmp.name)

            with fitz.open() as dst:
                dst.insert_pdf(src, from_page=start, to_page=end - 1)
                dst.save(str(tmp_path))

            max_retries = 5
            for attempt in range(1, max_retries + 1):
                try:
                    console.print(
                        f"    Batch {batch_idx+1}/{n_batches} "
                        f"(pages {start+1}–{end}) attempt {attempt}…"
                    )
                    batch_docs = parser.load_data(str(tmp_path))
                    if not batch_docs:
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

            for i, doc in enumerate(batch_docs):
                real_page = page_offset + i + 1
                doc.metadata.update(
                    {
                        "file_name":  pdf_path.stem,
                        "file_path":  str(pdf_path),
                        "page_label": str(real_page),
                        "source":     pdf_path.stem,
                        "parser":     "llamaparse",
                    }
                )
            all_docs.extend(batch_docs)
            page_offset += len(batch_docs)

    console.print(
        f"  [green]✓[/green] {pdf_path.name} → {len(all_docs)} pages parsed "
        f"across {n_batches} batches"
    )
    return all_docs


# ── Public API ────────────────────────────────────────────────────────────────

def parse_pdf(
    pdf_path: Path,
    backend: ParserBackend | None = None,
) -> List[Document]:
    """
    Parse a single PDF file into a list of LlamaIndex Documents.

    Args:
        pdf_path: Path to the PDF file.
        backend:  "pymupdf4llm" (default) or "llamaparse".
                  Falls back to the PARSER env var, then "pymupdf4llm".

    Each Document carries metadata:
        file_name, file_path, page_label, source, parser
    """
    backend = backend or DEFAULT_PARSER

    if backend == "llamaparse":
        return _parse_pdf_llamaparse(pdf_path)
    else:
        return _parse_pdf_pymupdf4llm(pdf_path)


def parse_all_pdfs(
    pdf_dir: Path | None = None,
    backend: ParserBackend | None = None,
) -> List[Document]:
    """
    Parse every PDF found in pdf_dir (defaults to config PDF_DIR).

    Args:
        pdf_dir: Directory containing PDF files.
        backend: "pymupdf4llm" (default) or "llamaparse".

    Returns a flat list of all Documents across all files.
    """
    pdf_dir = pdf_dir or cfg.PDF_DIR
    backend = backend or DEFAULT_PARSER
    pdf_files = sorted(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {pdf_dir}.\n"
            "Drop your dermatology textbook PDFs into data/pdfs/ and retry."
        )

    console.print(
        f"\n[bold]📄 Found {len(pdf_files)} PDF(s) to parse[/bold] "
        f"[dim](backend: {backend})[/dim]"
    )

    all_documents: List[Document] = []
    for pdf_path in pdf_files:
        docs = parse_pdf(pdf_path, backend=backend)
        all_documents.extend(docs)

    console.print(
        f"\n[bold green]✓ Parsing complete:[/bold green] "
        f"{len(all_documents)} total pages from {len(pdf_files)} file(s)"
    )
    return all_documents

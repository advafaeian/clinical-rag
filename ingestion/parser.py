"""
ingestion/parser.py
────────────────────
Supports three PDF parsing backends:

  • fitz_hybrid (default) — Correct reading order via pymupdf4llm's column-aware
                            layout engine, with best-effort heading hierarchy
                            recovered by looking up each ## heading's font size
                            in fitz span data. No API key needed.

                            Why hybrid? fitz alone reads columns by vertical
                            position, so the right column (which starts higher
                            on the page) is read before the left column
                            finishes. pymupdf4llm's layout engine handles
                            multi-column text correctly; we use fitz only to
                            classify heading levels, not to determine order.

  • pymupdf4llm           — Legacy flat-markdown backend. All headings come out
                            as ##, so no heading hierarchy. Use only if the
                            hybrid approach breaks on a specific PDF.

  • llamaparse            — Cloud-based, handles very complex layouts.
                            Requires LLAMA_PARSE_API_KEY.

Select backend via:
  PARSER env var / .env:   PARSER=fitz_hybrid  (default) | pymupdf4llm | llamaparse
  --parser CLI flag:        python ingest.py --parser fitz_hybrid

────────────────────────────────────────────────────────────────────────────────
HOW FITZ_HYBRID PARSING WORKS
────────────────────────────────────────────────────────────────────────────────

Step 1 — Column-correct markdown via pymupdf4llm
  pymupdf4llm's layout engine detects multi-column pages and reads them in
  left→right, top→bottom order. All headings are emitted as ##.

Step 2 — Font size discovery via fitz (Pass 1, unchanged)
  Walk every span on every page to find body text size and rank all larger/
  bolder styles as h1..hN. This table is built from the whole PDF so even
  rare chapter-title fonts are captured.

Step 3 — Heading level resolution
  For each ## line in the markdown, strip markdown syntax and look up the
  cleaned text in a {text → StyleKey} index built from fitz spans.
  The StyleKey is then looked up in the heading_map to get the level (1..N).
  Fallback: if the text isn't found (e.g. ligature differences), assign h1.

Step 4 — Blocks → Documents (unchanged logic)
  Walk the resolved blocks maintaining a breadcrumb stack and stamp
  heading_h1/h2/.../hN/heading_path onto every chunk's metadata.
  Sections with no heading inherit the previous heading (carry-forward).

Tunable globals
───────────────
  MAX_HEADING_LEVELS  — how many distinct heading levels to detect (default 6).
"""

from __future__ import annotations

import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from time import sleep
from typing import Dict, List, Literal, Optional, Tuple

import fitz  # PyMuPDF
from llama_index.core import Document
from rich.console import Console
from tqdm import tqdm

import config.settings as cfg

console = Console()

# ── Types ──────────────────────────────────────────────────────────────────────

ParserBackend = Literal["fitz_hybrid", "pymupdf4llm", "llamaparse"]
DEFAULT_PARSER: ParserBackend = os.getenv("PARSER", "fitz_hybrid")  # type: ignore[assignment]

_BOLD_FLAG = 1 << 4  # PyMuPDF span flag bitmask for bold

# ── Globals ────────────────────────────────────────────────────────────────────

MAX_HEADING_LEVELS: int = int(os.getenv("MAX_HEADING_LEVELS", "10"))

# How many pages to sample for Pass 1 (font-size/style discovery).
# Heading styles are fully established within the first chapter or two;
# scanning the whole document is redundant even for 3000-page textbooks.
# Override via env var, e.g. HEADING_DISCOVERY_PAGES=50 python ingest.py
HEADING_DISCOVERY_PAGES: int = int(os.getenv("HEADING_DISCOVERY_PAGES", "100"))

# Style key type: (rounded_size, is_bold, is_all_caps)
StyleKey = Tuple[float, bool, bool]

# Regex to strip markdown heading markers and inline formatting
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+")
_MD_INLINE_RE  = re.compile(r"[*_`~]+")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _round_size(size: float, step: float = 0.5) -> float:
    return round(size / step) * step


def _span_key(span: dict) -> StyleKey:
    text = span["text"].strip()
    return (
        _round_size(span["size"]),
        bool(span["flags"] & _BOLD_FLAG),
        bool(text and text.isupper()),
    )


def _dominant_style(line: dict) -> StyleKey:
    best = max(line["spans"], key=lambda s: len(s["text"]), default=None)
    if best is None:
        return (0.0, False, False)
    return _span_key(best)


def _normalize(text: str) -> str:
    """
    Aggressively normalize text for fuzzy matching between pymupdf4llm markdown
    and fitz raw spans. Differences in ligatures (ﬁ vs fi), whitespace, and
    punctuation can prevent exact matches.
    """
    # Expand common ligatures
    ligatures = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
    for lig, rep in ligatures.items():
        text = text.replace(lig, rep)
    return re.sub(r"\s+", " ", text).strip().lower()


# ── Pass 1: Font size / style discovery (shared with both fitz backends) ───────

def _build_heading_map_and_index(
    pdf: fitz.Document,
) -> Tuple[Dict[StyleKey, int], Dict[str, StyleKey]]:
    """
    Single pass over the PDF that produces both:
      • heading_map  — StyleKey → level (1..MAX_HEADING_LEVELS)
                       Built from the first HEADING_DISCOVERY_PAGES pages only;
                       heading styles are fully established within the first
                       chapter or two and do not vary through the document.
      • span_index   — normalized text → StyleKey, whole document.
                       Needed so we can look up the level of any ## heading
                       that pymupdf4llm emits on any page, including page 2800.

    style_chars is only accumulated for the sample window;
    span_index is accumulated for every page.
    """
    sample_size = min(len(pdf), HEADING_DISCOVERY_PAGES)

    style_chars: Counter = Counter()
    span_index: Dict[str, StyleKey] = {}

    for page_num, page in enumerate(tqdm(pdf, unit="page")):
        blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]
        for block in blocks:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                # ── span index (whole document) ────────────────────────────
                line_text = _normalize("".join(s["text"] for s in line["spans"]))
                if not line_text:
                    continue

                line_style = _dominant_style(line)
                if line_text not in span_index:
                    span_index[line_text] = line_style
                else:
                    existing_style = span_index[line_text]
                    if line_style > existing_style:
                        span_index[line_text] = line_style

                # ── style_chars (sample window only) ──────────────────────
                if page_num < sample_size:
                    for span in line["spans"]:
                        text = span["text"].strip()
                        if text:
                            style_chars[_span_key(span)] += len(text)

    # ── Derive heading_map from style_chars ───────────────────────────────
    if not style_chars:
        console.print("  [yellow]⚠ No text found in sample — heading map empty[/yellow]")
        return {}, span_index

    body_style: StyleKey = max(style_chars, key=lambda k: style_chars[k])
    body_size = body_style[0]

    # console.print(
    #     f"  [dim]Body text style: {body_size}pt "
    #     f"{'bold' if body_style[1] else 'regular'} "
    #     f"({'ALL-CAPS' if body_style[2] else 'mixed-case'}) "
    #     f"({style_chars[body_style]} chars)[/dim]"
    # )

    candidates = [
        key for key in style_chars
        if key != body_style and (
            key[0] > body_size
            or (key[0] == body_size and key[1])
            or (key[0] == body_size and key[2])
        )
    ]

    if not candidates:
        console.print("  [yellow]No heading styles found above body text[/yellow]")
        return {}, span_index

    candidates.sort(key=lambda k: (k[0], int(k[1]), int(k[2])), reverse=True)

    heading_map: Dict[StyleKey, int] = {
        key: level
        for level, key in enumerate(candidates[:MAX_HEADING_LEVELS], start=1)
    }

    return heading_map, span_index


# ── Hybrid: pymupdf4llm markdown → structured blocks ──────────────────────────

def _md_to_blocks(
    md_text: str,
    page_num: int,
    heading_map: Dict[StyleKey, int],
    span_index: Dict[str, StyleKey],
) -> List[dict]:
    """
    Convert a page's pymupdf4llm markdown string into the same structured block
    format used by _extract_blocks():
        {"type": "heading"|"body", "level": 0-N, "text": str, "page": int}

    Heading level resolution order:
      1. Look up normalized heading text in span_index → get StyleKey
      2. Look up StyleKey in heading_map → get level
      3. Fallback to the least significant seen heading if not found (text not in index, or style not ranked)
    """
    blocks: List[dict] = []
    body_lines: List[str] = []

    def _flush_body():
        text = " ".join(body_lines).strip()
        if text:
            blocks.append({"type": "body", "level": 0, "text": text, "page": page_num})
        body_lines.clear()

    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if _MD_HEADING_RE.match(line):
            _flush_body()
            # Strip ## markers and inline formatting to get clean heading text
            clean = _MD_HEADING_RE.sub("", line)
            clean = _MD_INLINE_RE.sub("", clean).strip()

            # Level lookup: span index → heading_map, fallback seen_max_heading
            norm = _normalize(clean)
            style = span_index.get(norm)
            seen_max_heading = max(heading_map.values() or [1])
            level = heading_map.get(style, seen_max_heading) if style else seen_max_heading

            blocks.append({"type": "heading", "level": level, "text": clean, "page": page_num})
        else:
            # Strip inline markdown for body text too (bold drug names, etc.)
            body_lines.append(_MD_INLINE_RE.sub("", line).strip())

    _flush_body()
    return blocks


# ── Blocks → LlamaIndex Documents (shared by all fitz-based backends) ─────────

def _blocks_to_documents(
    blocks: List[dict],
    pdf_path: Path,
    parser_name: str = "fitz_hybrid",
) -> List[Document]:
    """
    Walk structured blocks and produce one Document per logical section.

    Carry-forward behaviour (as configured):
      Sections with no heading inherit the previous heading breadcrumb rather
      than emitting an empty heading_path. This keeps orphaned body text
      (e.g. text before the first heading) attached to context.

    Metadata on every Document:
        file_name, file_path, page_label, source, parser
        heading_h1 .. heading_hN
        heading_path   — "H1 > H2 > ... > HN" breadcrumb
        section_title  — the immediate (closest) heading
    """
    headings: Dict[int, str] = {i: "" for i in range(1, MAX_HEADING_LEVELS + 1)}

    def _update(level: int, text: str) -> None:
        headings[level] = text
        for deeper in range(level + 1, MAX_HEADING_LEVELS + 1):
            headings[deeper] = ""

    def _crumb() -> dict:
        parts = [headings[i] for i in range(1, MAX_HEADING_LEVELS + 1) if headings[i]]
        meta = {}
        # meta = {f"heading_h{i}": headings[i] for i in range(1, MAX_HEADING_LEVELS + 1)}
        meta["heading_path"]  = " > ".join(parts)
        # meta["section_title"] = parts[-1] if parts else ""
        return meta

    # Initialise with empty breadcrumb; carry-forward kicks in after first heading
    last_meta: dict = _crumb()

    documents: List[Document] = []
    current_lines: List[str] = []
    current_page: int = 1
    current_meta: dict = last_meta

    def _flush() -> None:
        nonlocal last_meta
        text = "\n".join(current_lines).strip()
        if text:
            # Use carry-forward: if current_meta has no heading, reuse last_meta
            meta_to_use = current_meta if current_meta["heading_path"] else last_meta
            if current_meta["heading_path"]:
                last_meta = current_meta
            documents.append(Document(
                text=text,
                metadata={
                    # "file_name":  pdf_path.stem,
                    "file_path":  str(pdf_path),
                    "page_label": str(current_page),
                    # "source":     pdf_path.stem,
                    "parser":     parser_name,
                    **meta_to_use,
                },
            ))
    print("Converting to LlamaIndex documents...")
    for block in tqdm(blocks, unit="block"):
        if block["type"] == "heading":
            _flush()
            current_lines = []
            current_page = block["page"]
            _update(block["level"], block["text"])
            current_meta = _crumb()
            current_lines.append(block["text"])
        else:
            current_lines.append(block["text"])
            current_page = block["page"]

    _flush()
    return documents


# ── Public: fitz_hybrid backend ───────────────────────────────────────────────

def _parse_pdf_fitz_hybrid(pdf_path: Path) -> List[Document]:
    """
    Hybrid backend:
      • pymupdf4llm  → correct multi-column reading order, page chunks
      • fitz spans   → heading level classification
    """
    import pymupdf4llm

    console.print(f"  [cyan]Parsing (fitz_hybrid)[/cyan] {pdf_path.name} …")

    # ── Step 1: Heading map + span index (single fitz pass) ──────────────
    console.print("  [dim]Pass 1: style discovery and span index...[/dim]")
    with fitz.open(str(pdf_path)) as pdf:
        heading_map, span_index = _build_heading_map_and_index(pdf)

    if not heading_map:
        console.print(
            "  [yellow]⚠ No heading styles detected — "
            "all sections will be treated as h1[/yellow]"
        )
    # else:
    #     console.print("  [dim]Heading styles detected:[/dim]")
    #     for (size, bold, isupper), level in sorted(heading_map.items(), key=lambda x: x[1]):
    #         console.print(
    #             f"    h{level} → {size}pt "
    #             f"{'bold' if bold else 'regular'} "
    #             f"{'ALL-CAPS' if isupper else 'mixed-case'}"
    #         )


    # ── Step 2: Column-correct markdown via pymupdf4llm ────────────────────
    console.print("  [dim]Pass 2: extracting column-correct markdown…[/dim]")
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

    # ── Step 3: Convert markdown → structured blocks with level resolution ─
    all_blocks: List[dict] = []
    print("Processing chunks...")
    for chunk in tqdm(page_chunks, unit="chunk"):
        page_num = chunk["metadata"].get("page", 0) + 1
        blocks = _md_to_blocks(
            chunk["text"],
            page_num=page_num,
            heading_map=heading_map,
            span_index=span_index,
        )
        all_blocks.extend(blocks)

    # ── Step 4: Blocks → Documents ─────────────────────────────────────────
    documents = _blocks_to_documents(all_blocks, pdf_path, parser_name="fitz_hybrid")

    console.print(
        f"  [green]✓[/green] {pdf_path.name} → "
        f"{len(documents)} sections from {len(all_blocks)} blocks"
    )
    return documents


# ── Legacy pymupdf4llm backend (flat, no hierarchy) ───────────────────────────

def _parse_pdf_pymupdf4llm(pdf_path: Path) -> List[Document]:
    """Flat-markdown fallback. All headings → ##, no heading hierarchy."""
    import pymupdf4llm

    console.print(
        f"  [cyan]Parsing (pymupdf4llm)[/cyan] {pdf_path.name} … "
        f"[yellow](flat markdown — no heading hierarchy)[/yellow]"
    )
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
        page_num = chunk["metadata"].get("page", 0) + 1
        documents.append(Document(
            text=chunk["text"],
            metadata={
                "file_name":  pdf_path.stem,
                "file_path":  str(pdf_path),
                "page_label": str(page_num),
                "source":     pdf_path.stem,
                "parser":     "pymupdf4llm",
            },
        ))
    console.print(f"  [green]✓[/green] {pdf_path.name} → {len(documents)} pages parsed")
    return documents


# ── LlamaParse backend (unchanged) ────────────────────────────────────────────

LARGE_FILE_THRESHOLD_MB = 50
BATCH_SIZE_PAGES = 500


def _build_llamaparser():
    from llama_parse import LlamaParse
    return LlamaParse(
        api_key=cfg.LLAMA_PARSE_API_KEY,
        result_type=cfg.LLAMA_PARSE_RESULT_TYPE,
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
    parser = _build_llamaparser()
    size_mb = pdf_path.stat().st_size / (1024 * 1024)
    if size_mb > LARGE_FILE_THRESHOLD_MB:
        console.print(f"  [yellow]Large file ({size_mb:.0f} MB) — using batch upload[/yellow]")
        return _parse_pdf_llamaparse_batched(pdf_path, parser=parser)
    console.print(f"  [cyan]Parsing (llamaparse)[/cyan] {pdf_path.name} …")
    documents: List[Document] = parser.load_data(str(pdf_path))
    for i, doc in enumerate(documents):
        doc.metadata.update({
            "file_name":  pdf_path.stem,
            "file_path":  str(pdf_path),
            "page_label": str(i + 1),
            "source":     pdf_path.stem,
            "parser":     "llamaparse",
        })
    console.print(f"  [green]✓[/green] {pdf_path.name} → {len(documents)} pages parsed")
    return documents


def _parse_pdf_llamaparse_batched(
    pdf_path: Path,
    parser=None,
    batch_size: int = BATCH_SIZE_PAGES,
) -> List[Document]:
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
                    batch_docs = parser.load_data(str(tmp_path))
                    if not batch_docs:
                        raise ValueError("LlamaParse returned empty result")
                    break
                except Exception as e:
                    if attempt == max_retries:
                        tmp_path.unlink(missing_ok=True)
                        raise RuntimeError(f"Batch {batch_idx+1} failed: {e}") from e
                    sleep(2 ** attempt)
            tmp_path.unlink(missing_ok=True)
            for i, doc in enumerate(batch_docs):
                doc.metadata.update({
                    "file_name":  pdf_path.stem,
                    "file_path":  str(pdf_path),
                    "page_label": str(page_offset + i + 1),
                    "source":     pdf_path.stem,
                    "parser":     "llamaparse",
                })
            all_docs.extend(batch_docs)
            page_offset += len(batch_docs)
    console.print(
        f"  [green]✓[/green] {pdf_path.name} → "
        f"{len(all_docs)} pages across {n_batches} batches"
    )
    return all_docs


# ── Public API ────────────────────────────────────────────────────────────────

def parse_pdf(pdf_path: Path, backend: ParserBackend | None = None) -> List[Document]:
    """
    Parse a single PDF into LlamaIndex Documents.

    Default backend is fitz_hybrid:
      • Column reading order is correct (pymupdf4llm layout engine)
      • Best-effort heading hierarchy from fitz font-size analysis
      • Sections with no heading carry forward the previous heading breadcrumb

    Metadata on every Document:
        file_name, file_path, page_label, source, parser
        heading_h1 .. heading_hN
        heading_path   e.g. "Section 4 > Pathogenesis > The Mast Cell"
        section_title  immediate parent heading
    """
    backend = backend or DEFAULT_PARSER
    if backend == "llamaparse":
        return _parse_pdf_llamaparse(pdf_path)
    elif backend == "pymupdf4llm":
        return _parse_pdf_pymupdf4llm(pdf_path)
    else:
        return _parse_pdf_fitz_hybrid(pdf_path)


def parse_all_pdfs(
    pdf_dir: Path | None = None,
    backend: ParserBackend | None = None,
) -> List[Document]:
    """Parse every PDF in pdf_dir. Returns flat list of all Documents."""
    pdf_dir = pdf_dir or cfg.PDF_DIR
    backend = backend or DEFAULT_PARSER
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {pdf_dir}.\n"
            "Drop your PDFs into data/pdfs/ and retry."
        )
    console.print(
        f"\n[bold]📄 Found {len(pdf_files)} PDF(s) to parse[/bold] "
        f"[dim](backend: {backend}, max_heading_levels: {MAX_HEADING_LEVELS})[/dim]"
    )
    all_documents: List[Document] = []
    # for pdf_path in track(pdf_files, description="Parsing PDFs…"):
    for pdf_path in pdf_files:
        docs = parse_pdf(pdf_path, backend=backend)
        all_documents.extend(docs)
    console.print(
        f"\n[bold green]✓ Parsing complete:[/bold green] "
        f"{len(all_documents)} total sections from {len(pdf_files)} file(s)"
    )
    return all_documents

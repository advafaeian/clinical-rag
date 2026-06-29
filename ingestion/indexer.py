"""
ingestion/indexer.py
─────────────────────
Embeds TextNodes with the chosen provider and persists them
in a provider-scoped ChromaDB collection.

Key design decisions
────────────────────
• Provider-scoped collections  → e.g. "derm_boards_bge_m3", "derm_boards_voyage"
  Each provider gets its own collection so you can maintain multiple
  indexes simultaneously and switch at query time without re-ingesting.

• Provider stamp  → collection.metadata["derm_rag_embedding_provider"]
  Written at build time; read at load time for auto-detection.

• Auto-detection  → load_index(provider=None) reads the stamp and wires
  the correct embed model automatically. Query and doc embeddings
  are always guaranteed to match.
"""

from __future__ import annotations

from typing import List

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore
from rich.console import Console

import config.settings as cfg
from embeddings.providers import (
    EmbeddingProvider,
    build_embed_model,
    detect_provider,
    stamp_collection,
)

from time import sleep

console = Console()


# ─── ChromaDB client (singleton) ──────────────────────────────────────────────

_chroma_client: chromadb.PersistentClient | None = None


def get_chroma_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=str(cfg.CHROMA_PERSIST_DIR))
    return _chroma_client


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _collection_name(provider: EmbeddingProvider) -> str:
    return cfg.collection_name_for(provider.value)


def _get_or_create_collection(provider: EmbeddingProvider):
    client = get_chroma_client()
    return client.get_or_create_collection(_collection_name(provider))


def list_indexed_providers() -> list[str]:
    """Return provider names that already have a non-empty ChromaDB collection."""
    client  = get_chroma_client()
    indexed = []
    for provider in EmbeddingProvider:
        name = _collection_name(provider)
        try:
            col = client.get_collection(name)
            if col.count() > 0:
                indexed.append(provider.value)
        except Exception:
            pass
    return indexed


# ─── Core: build ──────────────────────────────────────────────────────────────

def already_indexed_files(provider: EmbeddingProvider) -> set[str]:
    """
    Return the set of file_path values already present in the collection.
    Used to skip re-ingesting PDFs that haven't changed.
    """
    client = get_chroma_client()
    name   = _collection_name(provider)
    try:
        col     = client.get_collection(name)
        results = col.get(include=["metadatas"])
        return {
            m["file_path"]
            for m in results["metadatas"]
            if m and "file_path" in m
        }
    except Exception:
        return set()


def build_index(
    nodes: List[TextNode],
    emb_provider: EmbeddingProvider | None = None,
) -> VectorStoreIndex:
    """
    Embed nodes with the chosen provider and store them in ChromaDB.

    Parameters
    ----------
    nodes    : Chunked TextNodes from ingestion/chunker.py
    provider : Which embedding provider to use.
               Defaults to cfg.EMBEDDING_PROVIDER from .env

    Deduplication
    -------------
    Nodes whose file_path is already present in the collection are skipped,
    so re-running ingest or using --pdf on an already-indexed file is safe.

    The collection is stamped with the embedding provider name so load_index()
    can auto-detect it later — no manual tracking needed.
    """
    if emb_provider is None:
        emb_provider = EmbeddingProvider.from_str(cfg.EMBEDDING_PROVIDER)

    # ── Deduplicate: drop nodes from files already in the collection ──────────
    indexed_files = already_indexed_files(emb_provider)
    if indexed_files:
        before = len(nodes)
        nodes  = [
            n for n in nodes
            if n.metadata.get("file_path", "") not in indexed_files
        ]
        skipped = before - len(nodes)
        if skipped:
            console.print(
                f"[dim]⟳ Skipped {skipped} nodes from {len(indexed_files)} "
                f"already-indexed file(s).[/dim]"
            )

    if not nodes:
        console.print("[yellow]⚠ Nothing new to index — all files already present.[/yellow]")
        # Still need to return a valid index
        collection      = _get_or_create_collection(emb_provider)
        embed_model     = build_embed_model(emb_provider)
        vector_store    = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        return VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            storage_context=storage_context,
            embed_model=embed_model,
        )

    collection_name = _collection_name(emb_provider)
    console.print(
        f"\n[bold]🔢 Embedding {len(nodes)} nodes[/bold] "
        f"→ collection [cyan]{collection_name}[/cyan]"
    )

    max_retries = 5
    for attempt in range(1, max_retries + 1):
        try:
            embed_model     = build_embed_model(emb_provider)
            collection      = _get_or_create_collection(emb_provider)
            vector_store    = ChromaVectorStore(chroma_collection=collection)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            
            index = VectorStoreIndex(
                nodes=nodes,
                storage_context=storage_context,
                embed_model=embed_model,
                show_progress=True,
            )
            break
        except Exception as e:
            if attempt == max_retries:
                raise

            console.print(
                f"[yellow]Attempt {attempt}/{max_retries} failed:[/yellow] {e}"
            )
            sleep(2**attempt)

    # Stamp the collection so retrieval can auto-detect the emb_provider
    stamp_collection(collection, emb_provider)

    console.print(
        f"[bold green]✓ Indexing complete.[/bold green] "
        f"Provider: [cyan]{provider.value}[/cyan]  |  "
        f"Vectors: {collection.count()}  |  "
        f"Path: {cfg.CHROMA_PERSIST_DIR}"
    )
    return index


# ─── Core: load (with auto-detection) ─────────────────────────────────────────

def load_index(
    provider: EmbeddingProvider | str | None = None,
) -> tuple[VectorStoreIndex, EmbeddingProvider]:
    """
    Load a pre-built ChromaDB index WITHOUT re-embedding.

    Auto-detection
    ──────────────
    If provider=None, the function reads the stamp from the collection
    metadata and automatically instantiates the correct embed model.
    This guarantees query vectors are produced by the same model that
    produced the document vectors at ingest time.

    Parameters
    ----------
    provider : Override which collection to load.
               None  → use cfg.EMBEDDING_PROVIDER from .env
               str   → e.g. "voyage", "bge_m3", "gemini"

    Returns
    -------
    (VectorStoreIndex, EmbeddingProvider)
    The index is ready for querying; the provider is returned so
    the caller can log / display which model is active.

    Raises
    ------
    RuntimeError  if the collection is empty (not yet ingested).
    """
    # Resolve provider
    if provider is None:
        provider = EmbeddingProvider.from_str(cfg.EMBEDDING_PROVIDER)
    elif isinstance(provider, str):
        provider = EmbeddingProvider.from_str(provider)

    client          = get_chroma_client()
    collection_name = _collection_name(provider)

    try:
        collection = client.get_collection(collection_name)
    except Exception:
        collection = None

    if collection is None or collection.count() == 0:
        available = list_indexed_providers()
        hint = (
            f"Available indexed providers: {available}\n"
            if available
            else "No providers indexed yet.\n"
        )
        raise RuntimeError(
            f"Collection '{collection_name}' is empty or does not exist.\n"
            f"{hint}"
            f"Run: python ingest.py --provider {provider.value}"
        )

    # ── Auto-detect the stamped provider (safety check) ──────────────────────
    # Even if the caller passed a provider, we verify it matches the stamp.
    try:
        stamped_provider = detect_provider(collection)
        if stamped_provider != provider:
            console.print(
                f"[yellow]⚠ Provider mismatch: requested '{provider.value}' "
                f"but collection was built with '{stamped_provider.value}'. "
                f"Using stamped provider.[/yellow]"
            )
            provider = stamped_provider
    except RuntimeError:
        # Old collection without stamp — trust the caller's provider arg
        console.print(
            "[yellow]⚠ No provider stamp found; "
            f"trusting --provider {provider.value}[/yellow]"
        )

    console.print(
        f"[bold green]✓ Loaded index:[/bold green] "
        f"{collection.count()} vectors  |  "
        f"provider=[cyan]{provider.value}[/cyan]  |  "
        f"collection=[cyan]{collection_name}[/cyan]"
    )

    embed_model     = build_embed_model(provider)
    vector_store    = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
        embed_model=embed_model,
    )
    return index, provider

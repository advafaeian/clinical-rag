"""
embeddings/providers.py
────────────────────────
Centralised registry for all supported embedding providers.

Supported providers
───────────────────
  gemini   → models/gemini-embedding-001  (Google AI, 768-dim)
             Rate-limit prone (429s); use batch_size=5 + exponential backoff
  bge_m3   → BAAI/bge-m3                  (HuggingFace Inference API, 1024-dim)
             Multilingual, strong on technical/medical text, no 429 issues
  voyage   → voyage-4-large               (Voyage AI, 2048-dim)
             Highest quality for long-context retrieval; best for medical text

Auto-detection
──────────────
Each ingestion stamps the collection metadata with the provider name.
At query time, load_index() reads this stamp and auto-builds the correct
embed model — so query and document embeddings always match.

Usage
─────
  from embeddings.providers import EmbeddingProvider, build_embed_model

  model = build_embed_model(EmbeddingProvider.BGE_M3)
  model = build_embed_model(EmbeddingProvider.VOYAGE)
  model = build_embed_model(EmbeddingProvider.GEMINI)

  # Auto-detect from a ChromaDB collection:
  provider = detect_provider(chroma_collection)
  model    = build_embed_model(provider)
"""

from __future__ import annotations

import os
import time
from enum import Enum
from typing import Any

from llama_index.core.embeddings import BaseEmbedding
from rich.console import Console

import config.settings as cfg

console = Console()


# ─── Provider enum ────────────────────────────────────────────────────────────

class EmbeddingProvider(str, Enum):
    GEMINI = "gemini"       # models/gemini-embedding-001
    BGE_M3 = "bge_m3"      # BAAI/bge-m3 via HF Inference API
    VOYAGE = "voyage"       # voyage-4-large via Voyage AI

    @classmethod
    def from_str(cls, value: str) -> "EmbeddingProvider":
        """Case-insensitive lookup. Raises ValueError if not found."""
        try:
            return cls(value.lower())
        except ValueError:
            valid = [e.value for e in cls]
            raise ValueError(
                f"Unknown embedding provider '{value}'. "
                f"Choose from: {valid}"
            )


# ─── Metadata key stored in ChromaDB collection ───────────────────────────────
# We write this into collection.metadata at ingest time so retrieval can
# auto-detect which embedding model to load.
PROVIDER_METADATA_KEY = "derm_rag_embedding_provider"


# ─── Builder ──────────────────────────────────────────────────────────────────

def build_embed_model(provider: EmbeddingProvider) -> BaseEmbedding:
    """
    Instantiate and return the correct LlamaIndex embedding model.

    Parameters
    ----------
    provider : EmbeddingProvider

    Returns
    -------
    A LlamaIndex BaseEmbedding-compatible model ready to use.
    """

    if provider == EmbeddingProvider.GEMINI:
        return _build_gemini()

    elif provider == EmbeddingProvider.BGE_M3:
        return _build_bge_m3()

    elif provider == EmbeddingProvider.VOYAGE:
        return _build_voyage()

    else:
        raise ValueError(f"Unhandled provider: {provider}")


# ─── Per-provider builders ────────────────────────────────────────────────────

def _build_gemini() -> BaseEmbedding:
    """
    Google gemini-embedding-001
    ────────────────────────────
    • Dim      : 768
    • Limit    : ~1 500 RPM on free tier → 429s on large corpora
    • Fix      : very small batch_size + retry wrapper below
    """
    api_key = cfg.GEMINI_API_KEY
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_GEMINI_KEY is required for the Gemini embedding provider."
        )

    from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

    console.print(
        "  [dim]Provider:[/dim] [cyan]Gemini[/cyan] "
        f"(models/gemini-embedding-001, batch={cfg.EMBEDDING_BATCH_SIZE})"
    )
    return _RateLimitedEmbedding(
        GoogleGenAIEmbedding(
            model_name="models/gemini-embedding-001",   # ← correct name
            api_key=api_key,
            embed_batch_size=cfg.EMBEDDING_BATCH_SIZE,
        )
    )


def _build_bge_m3() -> BaseEmbedding:
    """
    BAAI/bge-m3 via Hugging Face Inference API
    ───────────────────────────────────────────
    • Dim      : 1024
    • Provider : HuggingFace Inference Providers (serverless)
    • Strengths: multilingual, strong on technical/medical text
    • No rate-limit pain — generous free tier
    """
    hf_token = cfg.HF_TOKEN
    if not hf_token:
        raise EnvironmentError(
            "HF_TOKEN is required for the BGE-M3 embedding provider.\n"
            "Get a free token at https://huggingface.co/settings/tokens"
        )

    try:
        from llama_index.embeddings.huggingface_api import HuggingFaceInferenceAPIEmbedding
    except ImportError:
        raise ImportError(
            "Install with: pip install llama-index-embeddings-huggingface-api"
        )

    console.print(
        "  [dim]Provider:[/dim] [cyan]BGE-M3[/cyan] "
        "(BAAI/bge-m3 via HuggingFace Inference API, 1024-dim)"
    )
    return HuggingFaceInferenceAPIEmbedding(
        model_name="BAAI/bge-m3",
        token=hf_token,
    )


def _build_voyage() -> BaseEmbedding:
    """
    Voyage AI voyage-4-large
    ─────────────────────────
    • Dim      : 2048
    • Strengths: best-in-class retrieval quality, long context (32k tokens)
    • Ideal for long dermatology textbook passages
    """
    voyage_key = cfg.VOYAGE_API_KEY
    if not voyage_key:
        raise EnvironmentError(
            "VOYAGE_API_KEY is required for the Voyage AI embedding provider.\n"
            "Get a key at https://www.voyageai.com/"
        )

    try:
        from llama_index.embeddings.voyageai import VoyageEmbedding
    except ImportError:
        raise ImportError(
            "Install with: pip install llama-index-embeddings-voyageai"
        )

    console.print(
        "  [dim]Provider:[/dim] [cyan]Voyage AI[/cyan] "
        "(voyage-4-large, 2048-dim)"
    )
    return VoyageEmbedding(
        model_name="voyage-4-large",
        voyage_api_key=voyage_key,
    )


# ─── Auto-detection ───────────────────────────────────────────────────────────

def detect_provider(collection: Any) -> EmbeddingProvider:
    """
    Read the embedding provider that was stamped into a ChromaDB collection
    at ingest time, and return the matching EmbeddingProvider.

    Parameters
    ----------
    collection : chromadb Collection object

    Returns
    -------
    EmbeddingProvider

    Raises
    ------
    RuntimeError  if the collection has no provider stamp (old / foreign index)
    """
    metadata = collection.metadata or {}
    stamped  = metadata.get(PROVIDER_METADATA_KEY)

    if not stamped:
        raise RuntimeError(
            f"Collection '{collection.name}' has no embedding provider stamp.\n"
            f"This likely means it was created by an older version of DermRAG.\n"
            f"Run `python ingest.py --reset` to rebuild with provider tracking."
        )

    try:
        provider = EmbeddingProvider.from_str(stamped)
    except ValueError:
        raise RuntimeError(
            f"Collection has unknown provider stamp: '{stamped}'.\n"
            f"Run `python ingest.py --reset` to rebuild."
        )

    console.print(
        f"  [dim]Auto-detected embedding provider:[/dim] "
        f"[bold cyan]{provider.value}[/bold cyan]"
    )
    return provider


def stamp_collection(collection: Any, provider: EmbeddingProvider) -> None:
    """
    Write the provider name into ChromaDB collection metadata.
    Called once at the end of ingestion.

    ChromaDB metadata is a flat dict — we merge our key into it.
    """
    existing = dict(collection.metadata or {})
    existing[PROVIDER_METADATA_KEY] = provider.value
    collection.modify(metadata=existing)


# ─── 429-resilient wrapper ────────────────────────────────────────────────────

class _RateLimitedEmbedding(BaseEmbedding):
    """
    Thin wrapper that catches HTTP 429 errors from the Gemini embedding
    API and retries with exponential back-off (up to 5 attempts).

    All other providers don't need this; it's only applied to Gemini.
    """

    def __init__(self, inner: BaseEmbedding, max_retries: int = 5):
        # Store inner model — bypass Pydantic by using object.__setattr__
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_max_retries", max_retries)
        # Initialise BaseEmbedding (required)
        super().__init__(
            model_name=inner.model_name,
            embed_batch_size=inner.embed_batch_size,
        )

    def _retry(self, fn, *args, **kwargs):
        delay = 5.0
        for attempt in range(1, self._max_retries + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    if attempt == self._max_retries:
                        raise
                    console.print(
                        f"  [yellow]⚠ Gemini 429 — backing off {delay:.0f}s "
                        f"(attempt {attempt}/{self._max_retries})[/yellow]"
                    )
                    time.sleep(delay)
                    delay *= 2
                else:
                    raise

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._retry(self._inner._get_query_embedding, query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._retry(self._inner._get_text_embedding, text)

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._retry(self._inner._get_text_embeddings, texts)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embedding(text)

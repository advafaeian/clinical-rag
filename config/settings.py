"""
config/settings.py
──────────────────
Single source of truth for all configuration.
Reads from environment variables (or .env file).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
load_dotenv(Path(__file__).parent.parent / ".env")


# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
PDF_DIR  = DATA_DIR / "pdfs"
CHROMA_PERSIST_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", str(DATA_DIR / "chroma_db")))

# ─── API Keys ─────────────────────────────────────────────────────────────────
# Note: embedding provider keys are OPTIONAL at the module level —
# only the key for the chosen provider is validated at runtime.
LLAMA_PARSE_API_KEY: str       = os.getenv("LLAMA_PARSE_API_KEY", "")
GEMINI_API_KEY:      str       = os.getenv("GEMINI_API_KEY", "")
COHERE_API_KEY:      str       = os.getenv("COHERE_API_KEY", "")
CF_API_TOKEN:        str       = os.getenv("CF_API_TOKEN", "")        # BGE-M3 via Cloudflare Workers AI
CF_ACCOUNT_ID:       str       = os.getenv("CF_ACCOUNT_ID", "")        # Cloudflare account ID
VOYAGE_API_KEY:      str       = os.getenv("VOYAGE_API_KEY", "")      # Voyage AI

# ─── PDF Parser ───────────────────────────────────────────────────────────────
# "pymupdf4llm"  — local, free, no API key needed (default)
# "llamaparse"   — cloud, richer layout parsing, requires LLAMA_PARSE_API_KEY
PARSER: str = os.getenv("PARSER", "pymupdf4llm")

# ─── LlamaParse ───────────────────────────────────────────────────────────────
LLAMA_PARSE_RESULT_TYPE: str = os.getenv("LLAMA_PARSE_RESULT_TYPE", "markdown")
LLAMA_PARSE_LANGUAGE:    str = os.getenv("LLAMA_PARSE_LANGUAGE", "en")

# ─── Embeddings ───────────────────────────────────────────────────────────────
# EMBEDDING_PROVIDER controls which model is used at ingest time.
# Valid values: "gemini" | "bge_m3" | "voyage"
EMBEDDING_PROVIDER:   str = os.getenv("EMBEDDING_PROVIDER", "bge_m3")   # default: BGE-M3 (no 429s)
EMBEDDING_BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

# ─── ChromaDB ─────────────────────────────────────────────────────────────────
# Each provider gets its own collection so you can have all three indexed
# simultaneously and switch at query time without re-ingesting.
_BASE_COLLECTION = os.getenv("CHROMA_COLLECTION_BASE", "clinical_rag")

def collection_name_for(provider: str) -> str:
    """Return a provider-scoped collection name, e.g. 'clinical_rag_voyage'."""
    return f"{_BASE_COLLECTION}_{provider}"

# Convenience: the active collection based on current EMBEDDING_PROVIDER
CHROMA_COLLECTION_NAME: str = collection_name_for(EMBEDDING_PROVIDER)

# ─── Retrieval ────────────────────────────────────────────────────────────────
RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "15"))
RERANK_TOP_N:    int = int(os.getenv("RERANK_TOP_N", "5"))

# ─── LLM ──────────────────────────────────────────────────────────────────────
# LLM_PROVIDER controls which model answers the questions.
# Valid values: "gemini" | "deepseek"
LLM_PROVIDER:     str   = os.getenv("LLM_PROVIDER", "gemini")
GEMINI_MODEL:     str   = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-preview-05-20")
# Cloudflare Workers AI LLM — used when LLM_PROVIDER=deepseek
LLM_TEMPERATURE:  float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS:   int   = int(os.getenv("LLM_MAX_TOKENS", "2048"))

# ─── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE:    int = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "64"))

def validate(provider: str | None = None, parser: str | None = None):
    """
    Raise early if required keys are missing.
    Checks the provider-specific key in addition to always-required keys.
    LLAMA_PARSE_API_KEY is only required when parser='llamaparse'.
    """
    provider = provider or EMBEDDING_PROVIDER
    parser   = parser   or PARSER
    missing = []
 
    # LlamaParse key — only required when explicitly chosen
    if parser == "llamaparse" and not os.getenv("LLAMA_PARSE_API_KEY"):
        missing.append("LLAMA_PARSE_API_KEY  (required for PARSER=llamaparse)")
 
    # Always required
    if not os.getenv("COHERE_API_KEY"):
        missing.append("COHERE_API_KEY")
 
    # LLM key — only required when Gemini is the chosen LLM or embedding provider
    llm_provider = os.getenv("LLM_PROVIDER", "gemini")
    if llm_provider == "gemini" or provider == "gemini":
        if not os.getenv("GEMINI_API_KEY"):
            missing.append("GEMINI_API_KEY")
 
    # Provider-specific embedding key
    _provider_keys = {
        "gemini": "GEMINI_API_KEY",   # same key, already checked above
        "bge_m3": "CF_API_TOKEN",
        "voyage": "VOYAGE_API_KEY",
    }
    extra_key = _provider_keys.get(provider)
    if extra_key and extra_key not in ("GEMINI_API_KEY",) and not os.getenv(extra_key):
        missing.append(f"{extra_key}  (required for EMBEDDING_PROVIDER={provider})")
    # Also check CF_ACCOUNT_ID for bge_m3
    if provider == "bge_m3" and not os.getenv("CF_ACCOUNT_ID"):
        missing.append("CF_ACCOUNT_ID  (required for EMBEDDING_PROVIDER=bge_m3)")
 
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables:\n"
            + "\n".join(f"  • {k}" for k in missing)
            + "\nCopy .env.example → .env and fill in your keys."
        )
 
    # Ensure directories exist
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)

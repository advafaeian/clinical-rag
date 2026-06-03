# 🩺 DermRAG — Dermatology Board Exam Study Guide

A production-quality RAG pipeline for dermatology board exam prep.

## Architecture

```
PDFs (textbooks)
    │
    ▼
LlamaParse              ← Accurate PDF parsing (tables, figures, layouts)
    │
    ▼
LlamaIndex Nodes        ← Sentence-aware chunking + metadata
    │
    ▼
Embedding Provider      ← You choose one (or index all three):
  ├── BGE-M3            BAAI/bge-m3 via HF Inference API  (1024-dim, recommended)
  ├── Voyage AI         voyage-4-large                    (2048-dim, best quality)
  └── Gemini            models/gemini-embedding-001        (768-dim, rate-limit prone)
    │
    ▼
ChromaDB (local)        ← Provider-scoped collections (one per embedding model)
    │                      e.g.  derm_boards_bge_m3 / derm_boards_voyage / derm_boards_gemini
    ▼
Query
  → Auto-detect embedding (reads collection stamp → no mismatch possible)
  → Cohere reranker       (cross-encoder, top-N precision)
  → Gemini 2.5 Flash      (board-style answer + inline citations)
```

## Project Structure

```
derm-rag/
├── config/
│   └── settings.py              # All config, env vars, collection naming
├── embeddings/
│   └── providers.py             # EmbeddingProvider enum, build/detect/stamp
├── ingestion/
│   ├── parser.py                # LlamaParse PDF → Documents
│   ├── chunker.py               # SentenceSplitter chunking
│   └── indexer.py               # Embed + store; auto-detect on load
├── retrieval/
│   ├── retriever.py             # ChromaDB vector retrieval
│   └── reranker.py              # Cohere reranker wrapper
├── pipeline/
│   └── rag_pipeline.py          # End-to-end orchestration
├── evaluation/
│   └── eval_pipeline.py         # Faithfulness / Relevancy / Correctness evals
├── ui/
│   └── app.py                   # Streamlit study guide with provider selector
├── notebooks/
│   └── demo.ipynb               # Interactive walkthrough
├── data/
│   ├── pdfs/                    # Drop your textbook PDFs here
│   └── chroma_db/               # Auto-created, one sub-collection per provider
├── ingest.py                    # CLI: parse + embed + store
├── query.py                     # CLI: query the pipeline
├── requirements.txt
├── Makefile
└── .env.example
```

## Setup

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Configure
```bash
cp .env.example .env
# Fill in your API keys
```

### 3. Drop PDFs
```
data/pdfs/fitzpatrick_dermatology.pdf
data/pdfs/habif_clinical_dermatology.pdf
```

### 4. Ingest
```bash
# Recommended — BGE-M3, no rate limits
python ingest.py --provider bge_m3

# Best quality
python ingest.py --provider voyage

# You can index all three — each gets its own collection
python ingest.py --provider gemini
```

### 5. Query
```bash
# CLI
python query.py --provider bge_m3 "What is the Koebner phenomenon?"
python query.py --provider voyage --interactive

# Web UI (provider selector included)
streamlit run ui/app.py
```

### 6. Evaluate
```bash
python evaluation/eval_pipeline.py
```

## API Keys

| Service | Key | Required for |
|---------|-----|-------------|
| LlamaCloud | `LLAMA_CLOUD_API_KEY` | PDF parsing (always) |
| Google AI | `GOOGLE_API_KEY` | Gemini 2.5 Flash LLM (always) + Gemini embeddings |
| Cohere | `COHERE_API_KEY` | Reranker (always) |
| HuggingFace | `HF_TOKEN` | BGE-M3 embeddings only |
| Voyage AI | `VOYAGE_API_KEY` | Voyage embeddings only |

## Embedding Provider Comparison

| Provider | Dimensions | Notes |
|----------|-----------|-------|
| `bge_m3` | 1024 | Multilingual, strong medical text, generous free tier |
| `voyage` | 2048 | Best retrieval quality, 32k context window |
| `gemini` | 768 | May hit 429 rate limits; backoff built-in |

## Auto-Detection

At ingest time, each ChromaDB collection is **stamped** with the provider name.
At query time, `load_index()` reads this stamp and automatically instantiates
the matching embed model — query vectors are guaranteed to match document vectors
without any manual tracking on your part.

```python
# This just works — no need to remember which model you used:
pipeline = DermRAGPipeline.from_existing_index(provider="voyage")
```

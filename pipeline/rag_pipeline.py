"""
pipeline/rag_pipeline.py
─────────────────────────
Orchestrates the full RAG pipeline:

    Query
      │
      ▼
    ChromaDB Retrieval  (top-K candidates, auto-matched embedding)
      │
      ▼
    Cohere Reranker     (top-N precise passages)
      │
      ▼
    Gemini 2.5 Flash    (board-style answer + citations)
      │
      ▼
    RAGResponse

Auto-detection
──────────────
DermRAGPipeline.from_existing_index(provider="bge_m3") loads the
collection for that provider and auto-wires the matching embed model
(detected from the collection stamp) — query and document embeddings
are always guaranteed to use the same model.

Passing provider=None falls back to EMBEDDING_PROVIDER in .env.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from llama_index.core import VectorStoreIndex
from llama_index.core.llms import LLM
from llama_index.core.schema import NodeWithScore
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.postprocessor.cohere_rerank import CohereRerank
from llama_index.core.retrievers import VectorIndexRetriever
from rich.console import Console

import config.settings as cfg
from embeddings.providers import EmbeddingProvider
from ingestion.indexer    import load_index
from retrieval.retriever  import build_retriever, retrieve
from retrieval.reranker   import build_reranker, rerank

console = Console()


# ─── Prompt template ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are DermBoardBot, an expert dermatology board exam tutor.
Your role is to give precise, well-organised answers to dermatology questions
based ONLY on the provided context passages from dermatology textbooks.

Rules:
1. Answer directly and concisely — as you would for a board exam.
2. Cite sources inline as [Source: <display_source>] after each relevant fact.
3. If the context does not contain enough information, say so explicitly —
   do NOT hallucinate or use outside knowledge.
4. When relevant, structure your answer with:
   - Key facts / diagnosis
   - Pathophysiology (brief)
   - Classic exam findings / buzzwords
   - Treatment pearls
5. Flag any high-yield board exam associations with ⭐.
"""

CONTEXT_TEMPLATE = """\
=== CONTEXT PASSAGES ===
{context}
=== END CONTEXT ===

Question: {query}
"""


# ─── Response dataclass ───────────────────────────────────────────────────────

@dataclass
class RAGResponse:
    query:              str
    answer:             str
    embedding_provider: str = ""
    source_nodes:       List[NodeWithScore] = field(default_factory=list)
    retrieval_count:    int = 0
    reranked_count:     int = 0

    @property
    def sources(self) -> List[str]:
        """Unique source labels from the reranked nodes."""
        seen, result = set(), []
        for n in self.source_nodes:
            label = n.node.metadata.get("display_source", "Unknown source")
            if label not in seen:
                seen.add(label)
                result.append(label)
        return result


# ─── Pipeline class ───────────────────────────────────────────────────────────

class DermRAGPipeline:
    """
    End-to-end RAG pipeline for dermatology board exam Q&A.

    Usage
    -----
    # Use provider from .env:
    pipeline = DermRAGPipeline.from_existing_index()

    # Explicit provider:
    pipeline = DermRAGPipeline.from_existing_index(provider="voyage")

    response = pipeline.query("What is the Koebner phenomenon?")
    print(response.answer)
    print(response.embedding_provider)   # e.g. "voyage"
    """

    def __init__(
        self,
        index:              VectorStoreIndex,
        retriever:          VectorIndexRetriever,
        reranker:           CohereRerank,
        llm:                LLM,
        embedding_provider: EmbeddingProvider,
    ):
        self.index              = index
        self.retriever          = retriever
        self.reranker           = reranker
        self.llm                = llm
        self.embedding_provider = embedding_provider

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_existing_index(
        cls,
        provider: EmbeddingProvider | str | None = None,
    ) -> "DermRAGPipeline":
        """
        Load a pre-built ChromaDB index and wire up all components.

        The embedding model is auto-detected from the collection stamp —
        you never need to remember which model you used at ingest time.

        Parameters
        ----------
        provider : "gemini" | "bge_m3" | "voyage" | EmbeddingProvider | None
                   None → use EMBEDDING_PROVIDER from .env
        """
        if isinstance(provider, str):
            provider = EmbeddingProvider.from_str(provider)

        console.print("\n[bold]🚀 Initialising DermRAG Pipeline …[/bold]")

        # load_index auto-detects the embed model from the collection stamp
        index, detected_provider = load_index(provider=provider)

        retriever = build_retriever(index)
        reranker  = build_reranker()
        llm       = GoogleGenAI(
            model=cfg.GEMINI_MODEL,
            api_key=cfg.GEMINI_API_KEY,
            temperature=cfg.LLM_TEMPERATURE,
            max_tokens=cfg.LLM_MAX_TOKENS,
        )

        console.print(
            f"[bold green]✓ Pipeline ready.[/bold green]  "
            f"Embedding: [cyan]{detected_provider.value}[/cyan]  |  "
            f"LLM: [cyan]{cfg.GEMINI_MODEL}[/cyan]"
        )
        return cls(
            index=index,
            retriever=retriever,
            reranker=reranker,
            llm=llm,
            embedding_provider=detected_provider,
        )

    # ── Query ─────────────────────────────────────────────────────────────────

    def query(self, question: str) -> RAGResponse:
        """
        Run a dermatology question through the full RAG pipeline.

        Parameters
        ----------
        question : str  e.g. "Describe the treatment ladder for atopic dermatitis"

        Returns
        -------
        RAGResponse  with .answer, .sources, .embedding_provider
        """
        # 1. Vector retrieval (query is embedded with the same model as docs)
        candidates = retrieve(question, self.retriever)

        # 2. Rerank
        top_nodes = rerank(question, candidates, self.reranker)

        # 3. Build context string with source labels
        context_parts = []
        for i, node in enumerate(top_nodes, 1):
            src  = node.node.metadata.get("display_source", "Unknown")
            text = node.node.get_content().strip()
            context_parts.append(f"[{i}] {src}\n{text}")
        context = "\n\n---\n\n".join(context_parts)

        # 4. Call Gemini 2.5 Flash
        user_prompt = CONTEXT_TEMPLATE.format(context=context, query=question)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt},
        ]
        response = self.llm.chat(messages)
        answer   = response.message.content

        return RAGResponse(
            query=question,
            answer=answer,
            embedding_provider=self.embedding_provider.value,
            source_nodes=top_nodes,
            retrieval_count=len(candidates),
            reranked_count=len(top_nodes),
        )

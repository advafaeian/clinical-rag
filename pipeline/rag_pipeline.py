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
    LLM — user's choice:
      ├── Gemini 2.5 Flash        (Google AI, via LlamaIndex GoogleGenAI)
      └── DeepSeek-R1-Distill-Qwen-32B  (Cloudflare Workers AI, via httpx)
      │
      ▼
    RAGResponse

LLM providers
─────────────
  "gemini"    → gemini-2.5-flash-preview-05-20  (default)
  "deepseek"  → @cf/deepseek-ai/deepseek-r1-distill-qwen-32b
                Runs on Cloudflare Workers AI; same CF_API_TOKEN / CF_ACCOUNT_ID
                as the BGE-M3 embedding — no extra credentials needed.

Usage
─────
  # Default (Gemini):
  pipeline = ClinicalRAGPipeline.from_existing_index()

  # DeepSeek-R1 on Cloudflare:
  pipeline = ClinicalRAGPipeline.from_existing_index(llm_provider="deepseek")

  # Mix embedding + LLM providers freely:
  pipeline = ClinicalRAGPipeline.from_existing_index(
      provider="voyage",
      llm_provider="deepseek",
  )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List

import httpx
from llama_index.core import VectorStoreIndex
from llama_index.core.llms import LLM, CustomLLM, CompletionResponse, LLMMetadata, ChatMessage, MessageRole
from llama_index.core.schema import NodeWithScore
from llama_index.postprocessor.cohere_rerank import CohereRerank
from llama_index.core.retrievers import VectorIndexRetriever
from rich.console import Console

import config.settings as cfg
from embeddings.providers import EmbeddingProvider
from ingestion.indexer    import load_index
from retrieval.retriever  import build_retriever, retrieve
from retrieval.reranker   import build_reranker, rerank

console = Console()


# ─── LLM provider enum ────────────────────────────────────────────────────────

class LLMProvider(str, Enum):
    GEMINI   = "gemini"     # gemini-2.5-flash via Google AI
    DEEPSEEK = "deepseek"   # deepseek-r1-distill-qwen-32b via Cloudflare Workers AI

    @classmethod
    def from_str(cls, value: str) -> "LLMProvider":
        try:
            return cls(value.lower())
        except ValueError:
            valid = [e.value for e in cls]
            raise ValueError(
                f"Unknown LLM provider '{value}'. Choose from: {valid}"
            )


# ─── Prompt templates ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are ClinicalRAG, an expert physician assistant.
Your role is to give precise, well-organised answers to clinical questions
based ONLY on the provided context passages from medical textbooks.

Rules:
1. Answer directly and concisely, as a physician would expect.
2. Cite sources inline as [Source: <display_source>] after each relevant fact.
3. If the context does not contain enough information, say so explicitly —
   do NOT hallucinate or use outside knowledge.
4. When relevant, structure your answer with:
   - Key facts / diagnosis
   - Pathophysiology (brief)
   - Classic exam findings / buzzwords
   - Treatment pearls
5. Flag any high-yield clinical pearls or red flags with ⭐.
"""

CONTEXT_TEMPLATE = """\
=== CONTEXT PASSAGES ===
{context}
=== END CONTEXT ===

Question: {query}
"""


# ─── Cloudflare Workers AI LLM wrapper ───────────────────────────────────────

class _CloudflareLLM(CustomLLM):
    """
    LlamaIndex-compatible LLM backed by Cloudflare Workers AI.

    Calls:
        POST https://api.cloudflare.com/client/v4/accounts/{account_id}
             /ai/run/@cf/deepseek-ai/deepseek-r1-distill-qwen-32b

    Request body:
        {
          "messages": [{"role": "system"|"user"|"assistant", "content": "..."}],
          "max_tokens": 2048,
          "temperature": 0.1,
          "stream": false
        }

    Response body:
        {"result": {"response": "..."}, "success": true}

    Why not streaming?
        Streamlit renders the full answer at once anyway, and non-streaming
        keeps the code simple and error-handling clean.
    """

    cf_account_id: str
    cf_api_token:  str
    model_name_cf: str      # renamed to avoid clash with LlamaIndex's model_name
    temperature:   float = 0.1
    max_tokens_cf: int   = 2048  # renamed to avoid clash with LlamaIndex reserved field

    _ENDPOINT_TMPL: str = (
        "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    )

    def __init__(
        self,
        cf_account_id: str,
        cf_api_token:  str,
        model:         str  = "@cf/deepseek-ai/deepseek-r1-distill-qwen-32b",
        temperature:   float = 0.1,
        max_tokens:    int   = 2048,
    ):
        super().__init__(
            cf_account_id=cf_account_id,
            cf_api_token=cf_api_token,
            model_name_cf=model,
            temperature=temperature,
            max_tokens_cf=max_tokens,
            # LlamaIndex CustomLLM requires model_name
            model_name=model,
        )

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            model_name=self.model_name_cf,
            num_output=self.max_tokens_cf,
            is_chat_model=True,
        )

    def _endpoint(self) -> str:
        return self._ENDPOINT_TMPL.format(
            account_id=self.cf_account_id,
            model=self.model_name_cf,
        )

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.cf_api_token}",
            "Content-Type":  "application/json",
        }

    def _call_api(self, messages: list[dict]) -> str:
        """POST messages to Cloudflare and return the response text."""
        payload = {
            "messages":   messages,
            "max_tokens": self.max_tokens_cf,
            "temperature": self.temperature,
            "stream":     False,
        }
        response = httpx.post(
            self._endpoint(),
            headers=self._headers(),
            json=payload,
            timeout=120.0,   # R1-distill can be slower on first token
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Cloudflare Workers AI (LLM) returned HTTP {response.status_code}:\n"
                f"{response.text}"
            )
        body = response.json()
        if not body.get("success", False):
            raise RuntimeError(
                f"Cloudflare Workers AI (LLM) error: {body.get('errors', [])}"
            )
        return body["result"]["response"]

    # ── LlamaIndex CustomLLM interface ────────────────────────────────────────

    def complete(self, prompt: str, **kwargs) -> CompletionResponse:
        messages = [{"role": "user", "content": prompt}]
        text = self._call_api(messages)
        return CompletionResponse(text=text)

    def chat(self, messages, **kwargs):
        """Accept LlamaIndex ChatMessage list or plain dicts."""
        from llama_index.core.llms import ChatResponse, ChatMessage
        # Normalise: ChatMessage objects → plain dicts
        msgs = []
        for m in messages:
            if isinstance(m, dict):
                msgs.append(m)
            else:
                msgs.append({"role": m.role.value, "content": m.content})
        text = self._call_api(msgs)
        return ChatResponse(message=ChatMessage(role="assistant", content=text))

    def stream_complete(self, prompt: str, **kwargs):
        raise NotImplementedError("Streaming not implemented for _CloudflareLLM")

    def stream_chat(self, messages, **kwargs):
        raise NotImplementedError("Streaming not implemented for _CloudflareLLM")

    async def acomplete(self, prompt: str, **kwargs):
        return self.complete(prompt, **kwargs)

    async def achat(self, messages, **kwargs):
        return self.chat(messages, **kwargs)


# ─── LLM factory ──────────────────────────────────────────────────────────────

def _build_llm(llm_provider: LLMProvider) -> LLM:
    """Instantiate the chosen LLM."""

    if llm_provider == LLMProvider.GEMINI:
        if not cfg.GEMINI_API_KEY:
            raise EnvironmentError(
                "GEMINI_API_KEY is required when LLM_PROVIDER=gemini."
            )
        from llama_index.llms.google_genai import GoogleGenAI
        console.print(
            f"  [dim]LLM:[/dim] [cyan]Gemini[/cyan] ({cfg.GEMINI_MODEL})"
        )
        return GoogleGenAI(
            model=cfg.GEMINI_MODEL,
            api_key=cfg.GEMINI_API_KEY,
            temperature=cfg.LLM_TEMPERATURE,
            max_tokens=cfg.LLM_MAX_TOKENS,
        )

    elif llm_provider == LLMProvider.DEEPSEEK:
        if not cfg.CF_API_TOKEN:
            raise EnvironmentError(
                "CF_API_TOKEN is required when LLM_PROVIDER=deepseek.\n"
                "This is the same token used for BGE-M3 embeddings."
            )
        if not cfg.CF_ACCOUNT_ID:
            raise EnvironmentError(
                "CF_ACCOUNT_ID is required when LLM_PROVIDER=deepseek."
            )
        console.print(
            "  [dim]LLM:[/dim] [cyan]DeepSeek-R1[/cyan] "
            "(@cf/deepseek-ai/deepseek-r1-distill-qwen-32b via Cloudflare Workers AI)"
        )
        return _CloudflareLLM(
            cf_account_id=cfg.CF_ACCOUNT_ID,
            cf_api_token=cfg.CF_API_TOKEN,
            model="@cf/deepseek-ai/deepseek-r1-distill-qwen-32b",
            temperature=cfg.LLM_TEMPERATURE,
            max_tokens=cfg.LLM_MAX_TOKENS,
        )

    else:
        raise ValueError(f"Unhandled LLM provider: {llm_provider}")


# ─── Response dataclass ───────────────────────────────────────────────────────

@dataclass
class RAGResponse:
    query:              str
    answer:             str
    embedding_provider: str = ""
    llm_provider:       str = ""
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

class ClinicalRAGPipeline:
    """
    End-to-end RAG pipeline for clinical physician assistant Q&A.

    Usage
    -----
    pipeline = ClinicalRAGPipeline.from_existing_index()
    pipeline = ClinicalRAGPipeline.from_existing_index(llm_provider="deepseek")
    pipeline = ClinicalRAGPipeline.from_existing_index(
        provider="voyage", llm_provider="deepseek"
    )

    response = pipeline.query("What is the Koebner phenomenon?")
    print(response.answer)
    print(response.llm_provider)       # "gemini" or "deepseek"
    print(response.embedding_provider) # "bge_m3", "voyage", or "gemini"
    """

    def __init__(
        self,
        index:              VectorStoreIndex,
        retriever:          VectorIndexRetriever,
        reranker:           CohereRerank,
        llm:                LLM,
        embedding_provider: EmbeddingProvider,
        llm_provider:       LLMProvider,
    ):
        self.index              = index
        self.retriever          = retriever
        self.reranker           = reranker
        self.llm                = llm
        self.embedding_provider = embedding_provider
        self.llm_provider       = llm_provider

    @classmethod
    def from_existing_index(
        cls,
        provider:     EmbeddingProvider | str | None = None,
        llm_provider: LLMProvider | str | None       = None,
    ) -> "ClinicalRAGPipeline":
        """
        Load a pre-built ChromaDB index and wire up all components.

        Parameters
        ----------
        provider     : Embedding provider — "gemini" | "bge_m3" | "voyage" | None
                       None → EMBEDDING_PROVIDER from .env
        llm_provider : LLM provider — "gemini" | "deepseek" | None
                       None → LLM_PROVIDER from .env
        """
        if isinstance(provider, str):
            provider = EmbeddingProvider.from_str(provider)
        if llm_provider is None:
            llm_provider = LLMProvider.from_str(cfg.LLM_PROVIDER)
        elif isinstance(llm_provider, str):
            llm_provider = LLMProvider.from_str(llm_provider)

        console.print("\n[bold]🚀 Initialising ClinicalRAG Pipeline …[/bold]")

        index, detected_provider = load_index(provider=provider)
        retriever = build_retriever(index)
        reranker  = build_reranker()
        llm       = _build_llm(llm_provider)

        console.print(
            f"[bold green]✓ Pipeline ready.[/bold green]  "
            f"Embedding: [cyan]{detected_provider.value}[/cyan]  |  "
            f"LLM: [cyan]{llm_provider.value}[/cyan]"
        )
        return cls(
            index=index,
            retriever=retriever,
            reranker=reranker,
            llm=llm,
            embedding_provider=detected_provider,
            llm_provider=llm_provider,
        )

    def query(self, question: str) -> RAGResponse:
        """Run a clinical question through the full RAG pipeline."""
        # 1. Vector retrieval
        candidates = retrieve(question, self.retriever)

        # 2. Rerank
        top_nodes = rerank(question, candidates, self.reranker)

        # 3. Build context string
        context_parts = []
        for i, node in enumerate(top_nodes, 1):
            src  = node.node.metadata.get("display_source", "Unknown")
            text = node.node.get_content().strip()
            context_parts.append(f"[{i}] {src}\n{text}")
        context = "\n\n---\n\n".join(context_parts)

        # 4. Call LLM
        user_prompt = CONTEXT_TEMPLATE.format(context=context, query=question)
        # messages = [
        #     {"role": "system", "content": SYSTEM_PROMPT},
        #     {"role": "user",   "content": user_prompt},
        # ]
        messages = [
            ChatMessage(
                role=MessageRole.SYSTEM,
                content=SYSTEM_PROMPT,
            ),
            ChatMessage(
                role=MessageRole.USER,
                content=user_prompt,
            ),
        ]
        response = self.llm.chat(messages)
        answer   = response.message.content

        return RAGResponse(
            query=question,
            answer=answer,
            embedding_provider=self.embedding_provider.value,
            llm_provider=self.llm_provider.value,
            source_nodes=top_nodes,
            retrieval_count=len(candidates),
            reranked_count=len(top_nodes),
        )

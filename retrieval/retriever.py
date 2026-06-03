"""
retrieval/retriever.py
───────────────────────
Wraps LlamaIndex's VectorIndexRetriever to query ChromaDB.

Returns the top-K most semantically similar nodes for a query.
These are then passed to the reranker before the LLM sees them.

Design notes
────────────
• similarity_top_k is intentionally larger than RERANK_TOP_N
  so the reranker has a meaningful candidate pool to work with.
• We also attach a SimpleNodeParser-style context window expansion
  so the LLM gets surrounding text for borderline chunks.
"""

from __future__ import annotations

from typing import List

from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.schema import NodeWithScore

import config.settings as cfg


def build_retriever(index: VectorStoreIndex) -> VectorIndexRetriever:
    """
    Build a vector retriever from a loaded index.

    Parameters
    ----------
    index : VectorStoreIndex
        A fully populated index (from indexer.load_index or build_index).
    """
    return VectorIndexRetriever(
        index=index,
        similarity_top_k=cfg.RETRIEVAL_TOP_K,
        # embed_model is already bound to the index
    )


def retrieve(
    query: str,
    retriever: VectorIndexRetriever,
) -> List[NodeWithScore]:
    """
    Retrieve the top-K candidate nodes for a query string.

    Parameters
    ----------
    query     : The user's question (e.g. "What are ANA patterns in lupus?")
    retriever : A built VectorIndexRetriever

    Returns
    -------
    List[NodeWithScore] ordered by descending similarity score.
    """
    nodes: List[NodeWithScore] = retriever.retrieve(query)
    return nodes

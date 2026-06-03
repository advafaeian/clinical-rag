"""
retrieval/reranker.py
──────────────────────
Applies Cohere's cross-encoder reranker to the candidate nodes
returned by ChromaDB retrieval.

Why rerank?
───────────
Vector search is a fast but imperfect first pass — it finds
"roughly similar" text. The Cohere reranker (a cross-encoder)
scores each (query, passage) pair jointly, dramatically improving
precision at the cost of a small latency hit.

For medical board exam Q&A, precision matters more than recall:
we'd rather give 5 highly relevant paragraphs than 15 noisy ones.
"""

from __future__ import annotations

from typing import List

from llama_index.core.schema import NodeWithScore
from llama_index.postprocessor.cohere_rerank import CohereRerank

import config.settings as cfg


def build_reranker() -> CohereRerank:
    """Instantiate the Cohere reranker."""
    return CohereRerank(
        api_key=cfg.COHERE_API_KEY,
        top_n=cfg.RERANK_TOP_N,
        model="rerank-english-v3.0",   # best English reranker as of 2024
    )


def rerank(
    query: str,
    nodes: List[NodeWithScore],
    reranker: CohereRerank | None = None,
) -> List[NodeWithScore]:
    """
    Rerank candidate nodes using Cohere.

    Parameters
    ----------
    query    : The original user query
    nodes    : Candidate nodes from vector retrieval
    reranker : Optional pre-built reranker (built fresh if None)

    Returns
    -------
    Top RERANK_TOP_N nodes re-scored by Cohere, in descending order.
    """
    reranker = reranker or build_reranker()

    # CohereRerank expects a QueryBundle — wrap the query string
    from llama_index.core.schema import QueryBundle
    query_bundle = QueryBundle(query_str=query)

    reranked: List[NodeWithScore] = reranker.postprocess_nodes(
        nodes, query_bundle=query_bundle
    )
    return reranked

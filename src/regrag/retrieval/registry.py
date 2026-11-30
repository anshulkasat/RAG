from __future__ import annotations

from typing import Dict, Type

from regrag.retrieval.base import Retriever
from regrag.retrieval.vector import VectorRetriever
from regrag.retrieval.bm25 import BM25Retriever
from regrag.retrieval.hybrid import HybridRetriever
from regrag.retrieval.reranker import RerankRetriever

RETRIEVER_REGISTRY: Dict[str, Type[Retriever]] = {
    "vector": VectorRetriever,
    "bm25": BM25Retriever,
    "hybrid": HybridRetriever,
    "hybrid_rerank": RerankRetriever,
    "rerank": RerankRetriever,
}


def get_retriever(mode: str, **kwargs) -> Retriever:
    """Retrieve an instantiated retriever by mode name.
    
    Supported modes: 'vector', 'bm25', 'hybrid', 'hybrid_rerank'.
    """
    mode_clean = mode.strip().lower()
    retriever_cls = RETRIEVER_REGISTRY.get(mode_clean)
    if retriever_cls is None:
        valid_modes = list(RETRIEVER_REGISTRY.keys())
        raise ValueError(
            f"Unknown retrieval mode: '{mode}'. Valid supported modes are: {valid_modes}"
        )
    return retriever_cls(**kwargs)

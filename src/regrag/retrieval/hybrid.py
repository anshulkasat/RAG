from __future__ import annotations

from typing import Dict, List, Optional

from regrag.config import get_config
from regrag.retrieval.base import RetrievedChunk, Retriever
from regrag.retrieval.bm25 import BM25Retriever
from regrag.retrieval.vector import VectorRetriever


def rrf_score(rank: int, k: int = 60) -> float:
    """Standard Reciprocal Rank Fusion score: 1.0 / (k + rank)."""
    return 1.0 / (k + rank)


class HybridRetriever:
    """Combines Vector and BM25 retrievers using Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        vector_retriever: Optional[Retriever] = None,
        bm25_retriever: Optional[Retriever] = None,
        candidate_pool: Optional[int] = None,
        rrf_k: Optional[int] = None,
        weighted: bool = False,
        weight_vector: float = 0.5,
        weight_bm25: float = 0.5,
    ):
        config = get_config()
        self.vector_retriever = vector_retriever or VectorRetriever()
        self.bm25_retriever = bm25_retriever or BM25Retriever()
        self.candidate_pool = candidate_pool or config.retrieval.candidate_pool
        self.rrf_k = rrf_k if rrf_k is not None else config.retrieval.rrf_k
        self.top_k = config.retrieval.top_k
        self.weighted = weighted
        self.weight_vector = weight_vector
        self.weight_bm25 = weight_bm25

    def retrieve(self, query: str, k: Optional[int] = None) -> List[RetrievedChunk]:
        """Retrieve candidates from both Vector and BM25, then fuse via RRF."""
        effective_k = k if k is not None else self.top_k
        pool_size = max(self.candidate_pool, effective_k)

        # Retrieve top candidates from both channels
        vec_results = self.vector_retriever.retrieve(query, k=pool_size)
        bm25_results = self.bm25_retriever.retrieve(query, k=pool_size)

        # Map chunk_id to fused data
        chunk_objects: Dict[str, RetrievedChunk] = {}
        rrf_scores: Dict[str, float] = {}

        w_vec = self.weight_vector if self.weighted else 1.0
        w_bm25 = self.weight_bm25 if self.weighted else 1.0

        for r in vec_results:
            chunk_objects[r.chunk_id] = r
            rrf_scores[r.chunk_id] = rrf_scores.get(r.chunk_id, 0.0) + w_vec * rrf_score(r.rank, k=self.rrf_k)

        for r in bm25_results:
            if r.chunk_id not in chunk_objects:
                chunk_objects[r.chunk_id] = r
            rrf_scores[r.chunk_id] = rrf_scores.get(r.chunk_id, 0.0) + w_bm25 * rrf_score(r.rank, k=self.rrf_k)

        # Sort descending by RRF fused score
        sorted_chunk_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:effective_k]

        final_chunks: List[RetrievedChunk] = []
        for rank, cid in enumerate(sorted_chunk_ids, start=1):
            base_c = chunk_objects[cid]
            final_chunks.append(
                RetrievedChunk(
                    chunk_id=base_c.chunk_id,
                    text=base_c.text,
                    metadata=base_c.metadata,
                    score=float(rrf_scores[cid]),
                    rank=rank,
                )
            )

        return final_chunks

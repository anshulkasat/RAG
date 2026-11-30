from __future__ import annotations

import logging
import math
import os
import time
from typing import List, Optional

# Set offline flags before importing huggingface/transformers
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from sentence_transformers import CrossEncoder

from regrag.config import get_config
from regrag.retrieval.base import RetrievedChunk, Retriever
from regrag.retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)


def sigmoid(x: float) -> float:
    """Compute sigmoid function to map logits to [0, 1]."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)


class RerankRetriever:
    """Retrieves candidates using HybridRetriever and rescores them using a Cross-Encoder."""

    def __init__(
        self,
        candidate_retriever: Optional[Retriever] = None,
        model_name: Optional[str] = None,
        device: str = "cpu",
        batch_size: int = 32,
    ):
        config = get_config()
        self.candidate_retriever = candidate_retriever or HybridRetriever()
        self.model_name = model_name or config.reranker.model
        self.top_k = config.retrieval.top_k
        self.candidate_pool = config.retrieval.candidate_pool
        self.device = device
        self.batch_size = batch_size

        logger.info(f"Loading CrossEncoder reranker model: {self.model_name} on {self.device}")
        self.cross_encoder = CrossEncoder(self.model_name, device=self.device)

    def retrieve(self, query: str, k: Optional[int] = None) -> List[RetrievedChunk]:
        """Retrieve top candidate pool, score query-chunk pairs, normalize, and return top-k."""
        effective_k = k if k is not None else self.top_k
        pool_k = max(self.candidate_pool, effective_k)

        # 1. Retrieve candidates from base retriever (Hybrid)
        candidates = self.candidate_retriever.retrieve(query, k=pool_k)
        if not candidates:
            return []

        # 2. Form pairs for Cross-Encoder scoring
        pairs = [(query, c.text) for c in candidates]

        t0 = time.time()
        raw_scores = self.cross_encoder.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        latency_ms = round((time.time() - t0) * 1000, 2)
        logger.info(f"Reranked {len(pairs)} pairs in {latency_ms}ms")

        # 3. Apply sigmoid normalization to raw logits to map to [0, 1]
        scored_candidates = []
        for c, raw_score in zip(candidates, raw_scores):
            norm_score = sigmoid(float(raw_score))
            scored_candidates.append((c, norm_score))

        # 4. Sort descending by rerank score
        scored_candidates.sort(key=lambda item: item[1], reverse=True)

        # 5. Build final top-k RetrievedChunk list
        reranked_chunks: List[RetrievedChunk] = []
        for rank, (c, score) in enumerate(scored_candidates[:effective_k], start=1):
            reranked_chunks.append(
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    text=c.text,
                    metadata=c.metadata,
                    score=score,
                    rank=rank,
                )
            )

        return reranked_chunks

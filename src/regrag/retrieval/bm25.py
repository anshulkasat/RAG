from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from regrag.config import get_config
from regrag.indexing.bm25_store import BM25Index
from regrag.retrieval.base import RetrievedChunk, Retriever


class BM25Retriever:
    """Retriever implementation using BM25Okapi over indexed chunks."""

    def __init__(self, index_dir: Optional[str | Path] = None):
        config = get_config()
        self.index_dir = Path(index_dir or getattr(config.paths, "bm25_index_dir", "data/bm25_index"))
        self.top_k = config.retrieval.top_k
        self.bm25_index = BM25Index(index_dir=self.index_dir)
        # Attempt to load immediately if index files exist
        if (self.index_dir / "bm25.pkl").exists():
            self.bm25_index.load()

    def retrieve(self, query: str, k: Optional[int] = None) -> List[RetrievedChunk]:
        """Retrieve top-k chunks using BM25."""
        effective_k = k if k is not None else self.top_k
        return self.bm25_index.search(query=query, k=effective_k)

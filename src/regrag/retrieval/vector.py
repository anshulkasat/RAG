from __future__ import annotations

from typing import List, Optional
from regrag.config import get_config
from regrag.indexing.vector_store import VectorStore
from regrag.retrieval.base import RetrievedChunk, Retriever


class VectorRetriever(Retriever):
    """Vector similarity retriever querying persistent Chroma index."""

    def __init__(self, vector_store: Optional[VectorStore] = None):
        self.vector_store = vector_store or VectorStore()

    def retrieve(self, query: str, k: int | None = None) -> List[RetrievedChunk]:
        config = get_config()
        top_k = k if k is not None else config.retrieval.top_k
        results = self.vector_store.query(query, k=top_k)

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        retrieved: List[RetrievedChunk] = []
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(ids, documents, metadatas, distances), start=1
        ):
            # Chroma returns cosine distance in [0, 2].
            # Convert to cosine similarity score: 1 - distance
            similarity = 1.0 - float(dist)
            retrieved.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=doc,
                    metadata=meta,
                    score=similarity,
                    rank=rank,
                )
            )

        return retrieved

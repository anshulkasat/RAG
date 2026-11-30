from __future__ import annotations

import os
# Ensure offline mode uses cached models without waiting for network timeouts
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from typing import List, Sequence
from sentence_transformers import SentenceTransformer
from regrag.config import get_config


class Embedder:
    """Wrapper around sentence-transformers embedding models.

    Handles BGE query instruction prefix for queries only, ensuring passages are encoded directly.
    """

    def __init__(self, model_name: str | None = None, query_instruction: str | None = None):
        config = get_config()
        self.model_name = model_name or config.embedding.model
        self.query_instruction = (
            query_instruction
            if query_instruction is not None
            else config.embedding.query_instruction
        )
        self.batch_size = config.embedding.batch_size
        self._model = SentenceTransformer(self.model_name)

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a list of passage texts without query instruction prefix."""
        if not texts:
            return []
        embeddings = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query, prefixing with query_instruction if applicable."""
        # For BGE models, query instruction prefix is recommended for search queries
        text = f"{self.query_instruction}{query}" if self.query_instruction else query
        embedding = self._model.encode(
            text,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embedding.tolist()

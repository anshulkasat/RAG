from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Protocol


@dataclass
class RetrievedChunk:
    """Represents a retrieved passage chunk with associated metadata, score, and rank."""

    chunk_id: str
    text: str
    metadata: Dict[str, Any]
    score: float
    rank: int


class Retriever(Protocol):
    """Protocol that all RegRAG retrievers must satisfy."""

    def retrieve(self, query: str, k: int) -> List[RetrievedChunk]:
        """Retrieve top-k chunks for the given query."""
        ...

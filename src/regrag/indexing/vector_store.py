from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.config import Settings
from regrag.config import get_config
from regrag.indexing.embedder import Embedder

COLLECTION_NAME = "regrag_chunks"


class VectorStore:
    """Persistent Chroma vector store manager for RegRAG chunks."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        embedder: Optional[Embedder] = None,
    ):
        config = get_config()
        self.persist_dir = Path(persist_dir or config.paths.chroma_db_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or Embedder()

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self._collection.count()

    def build_from_chunks_file(
        self,
        chunks_file: str | Path | None = None,
        batch_size: int = 128,
    ) -> int:
        """Load chunks from chunks.jsonl, compute embeddings, and store them with metadata in Chroma."""
        config = get_config()
        path = Path(chunks_file or config.paths.chunks_file)
        if not path.exists():
            raise FileNotFoundError(f"Chunks file not found at: {path}")

        chunks: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))

        if not chunks:
            return 0

        # Reset or clear existing collection before rebuilding
        try:
            self._client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass
        self._collection = self._client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        total = len(chunks)
        for i in range(0, total, batch_size):
            batch = chunks[i : i + batch_size]
            ids = [item["chunk_id"] for item in batch]
            documents = [item["text"] for item in batch]
            metadatas = [
                {
                    "chunk_id": item["chunk_id"],
                    "doc_id": item["doc_id"],
                    "doc_title": item["doc_title"],
                    "page_start": item["page_start"],
                    "page_end": item["page_end"],
                    "clause_start": item.get("clause_start") if item.get("clause_start") is not None else -1,
                    "clause_end": item.get("clause_end") if item.get("clause_end") is not None else -1,
                    "chapter": item.get("chapter") or "",
                    "section_heading": item.get("section_heading") or "",
                    "chunk_type": item.get("chunk_type") or "body",
                    "token_count": item["token_count"],
                }
                for item in batch
            ]
            embeddings = self.embedder.embed_documents(documents)

            self._collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )

        return total

    def query(
        self,
        query_text: str,
        k: int = 5,
    ) -> Dict[str, Any]:
        """Query Chroma using embedder's query embedding."""
        query_embedding = self.embedder.embed_query(query_text)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        return results

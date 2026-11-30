import json
import pytest
from pathlib import Path
from regrag.indexing.embedder import Embedder
from regrag.indexing.vector_store import VectorStore
from regrag.retrieval.vector import VectorRetriever


class MockEmbedder:
    """Fast deterministic mock embedder for unit tests."""

    def __init__(self, dim: int = 16):
        self.dim = dim
        self.query_instruction = ""

    def embed_documents(self, texts):
        # Generate simple normalized vectors based on text hash
        results = []
        for text in texts:
            val = float(abs(hash(text)) % 100) / 100.0
            vec = [val] * self.dim
            norm = (sum(x**2 for x in vec) ** 0.5) or 1.0
            results.append([x / norm for x in vec])
        return results

    def embed_query(self, query):
        val = float(abs(hash(query)) % 100) / 100.0
        vec = [val] * self.dim
        norm = (sum(x**2 for x in vec) ** 0.5) or 1.0
        return [x / norm for x in vec]


def test_vector_retriever(tmp_path: Path):
    chunks_file = tmp_path / "chunks.jsonl"
    chroma_dir = tmp_path / "chroma"

    sample_chunks = [
        {
            "chunk_id": "doc1_c0001",
            "doc_id": "doc1",
            "doc_title": "Digital Lending Norms",
            "page_start": 1,
            "page_end": 1,
            "section_heading": "1. Scope",
            "text": "This circular sets out requirements for digital lending apps and loan service providers.",
            "token_count": 14,
        },
        {
            "chunk_id": "doc1_c0002",
            "doc_id": "doc1",
            "doc_title": "Digital Lending Norms",
            "page_start": 2,
            "page_end": 2,
            "section_heading": "2. Cooling off period",
            "text": "A cooling off period of at least three days shall be provided for borrowers to exit loan contracts.",
            "token_count": 18,
        },
        {
            "chunk_id": "doc2_c0001",
            "doc_id": "doc2",
            "doc_title": "NPA Classification Directives",
            "page_start": 5,
            "page_end": 5,
            "section_heading": "5. Asset Classification",
            "text": "An asset shall be classified as non-performing when interest or principal remains overdue for 90 days.",
            "token_count": 17,
        },
    ]

    with open(chunks_file, "w", encoding="utf-8") as f:
        for c in sample_chunks:
            f.write(json.dumps(c) + "\n")

    mock_embedder = MockEmbedder()
    store = VectorStore(persist_dir=chroma_dir, embedder=mock_embedder)
    indexed = store.build_from_chunks_file(chunks_file)
    assert indexed == 3
    assert store.count() == 3

    retriever = VectorRetriever(vector_store=store)
    results = retriever.retrieve("cooling off period for digital loans", k=2)

    # Validate output contract
    assert len(results) == 2
    for r in results:
        assert r.chunk_id in ["doc1_c0001", "doc1_c0002", "doc2_c0001"]
        assert len(r.text) > 0
        assert "doc_title" in r.metadata
        assert "page_start" in r.metadata
        assert isinstance(r.score, float)
        assert r.rank in [1, 2]

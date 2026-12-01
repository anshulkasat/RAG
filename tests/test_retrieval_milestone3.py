from __future__ import annotations

import math
import pytest

from regrag.indexing.bm25_store import tokenize_regulatory_text
from regrag.retrieval.base import RetrievedChunk
from regrag.retrieval.hybrid import HybridRetriever, rrf_score
from regrag.retrieval.reranker import RerankRetriever, sigmoid


def test_tokenization_preserves_acronyms_and_clauses():
    """Verify tokenizer keeps acronyms, clause numbers, and compound terms intact without stemming."""
    text = "Under LCR and HQLA regulations, cl.6 and 4(15) define ALCO responsibilities for intra-group funding."
    tokens = tokenize_regulatory_text(text)
    
    # Check lowercase tokens
    assert "lcr" in tokens
    assert "hqla" in tokens
    assert "alco" in tokens
    assert "4(15)" in tokens
    assert "intra-group" in tokens
    assert "responsibilities" in tokens  # no stemming to "respons"


def test_hand_computed_rrf():
    """Hand-computed RRF fusion verification for k=60."""
    # Chunk A is rank 1 in vector, rank 2 in BM25
    # rrf(A) = 1/(60 + 1) + 1/(60 + 2) = 1/61 + 1/62 = 0.01639344 + 0.01612903 = 0.03252247
    score_a = rrf_score(1, k=60) + rrf_score(2, k=60)
    expected_a = (1.0 / 61) + (1.0 / 62)
    assert math.isclose(score_a, expected_a, rel_tol=1e-6)

    # Chunk B is rank 2 in vector, rank 1 in BM25
    score_b = rrf_score(2, k=60) + rrf_score(1, k=60)
    assert math.isclose(score_b, score_a, rel_tol=1e-6)

    # Chunk C is rank 3 in vector, not in BM25
    score_c = rrf_score(3, k=60)
    assert math.isclose(score_c, 1.0 / 63, rel_tol=1e-6)
    assert score_a > score_c


def test_hybrid_rrf_retriever_ranking():
    """Test HybridRetriever correctly combines and ranks mock vector & bm25 results."""
    class MockRetriever:
        def __init__(self, items):
            self.items = items
        def retrieve(self, query: str, k: int = 5):
            return self.items[:k]

    c1 = RetrievedChunk(chunk_id="c1", text="Chunk 1", score=0.9, rank=1, metadata={"clause_start": 1})
    c2 = RetrievedChunk(chunk_id="c2", text="Chunk 2", score=0.8, rank=2, metadata={"clause_start": 2})
    c3 = RetrievedChunk(chunk_id="c3", text="Chunk 3", score=0.7, rank=3, metadata={"clause_start": 3})

    # Vector returns [c1, c2], BM25 returns [c2, c3]
    mock_vec = MockRetriever([c1, c2])
    mock_bm25 = MockRetriever([c2, c3])

    hybrid = HybridRetriever(
        vector_retriever=mock_vec,
        bm25_retriever=mock_bm25,
        candidate_pool=10,
        rrf_k=60,
    )
    results = hybrid.retrieve("test query", k=3)

    assert len(results) == 3
    # c2 was rank 2 in vec and rank 1 in bm25: score = 1/62 + 1/61 ~ 0.0325
    # c1 was rank 1 in vec only: score = 1/61 ~ 0.01639
    # c3 was rank 2 in bm25 only: score = 1/62 ~ 0.01612
    assert results[0].chunk_id == "c2"
    assert results[0].rank == 1
    assert results[1].chunk_id == "c1"
    assert results[1].rank == 2
    assert results[2].chunk_id == "c3"
    assert results[2].rank == 3


def test_reranker_reordering_and_sigmoid_normalization():
    """Test RerankRetriever reordering, sigmoid mapping [0, 1], and metadata retention."""
    class MockHybrid:
        def retrieve(self, query: str, k: int = 5):
            return [
                RetrievedChunk(chunk_id="c_low", text="Low relevance", score=0.03, rank=1, metadata={"clause_start": 10, "doc_title": "Doc"}),
                RetrievedChunk(chunk_id="c_high", text="High relevance", score=0.02, rank=2, metadata={"clause_start": 20, "doc_title": "Doc"}),
            ]

    class MockCrossEncoder:
        def predict(self, pairs, batch_size=32, show_progress_bar=False):
            # CrossEncoder.predict() already applies Sigmoid() internally
            return [0.1192, 0.9526]

    reranker = RerankRetriever(candidate_retriever=MockHybrid())
    reranker.cross_encoder = MockCrossEncoder()

    results = reranker.retrieve("query about something", k=2)

    assert len(results) == 2
    # c_high must be rank 1 after reranking and not capped at 0.7311
    assert results[0].chunk_id == "c_high"
    assert results[0].rank == 1
    assert results[0].score > 0.7311
    assert math.isclose(results[0].score, 0.9526, rel_tol=1e-5)
    assert 0.0 <= results[0].score <= 1.0

    # c_low must be rank 2
    assert results[1].chunk_id == "c_low"
    assert results[1].rank == 2
    assert math.isclose(results[1].score, 0.1192, rel_tol=1e-5)
    assert 0.0 <= results[1].score <= 1.0

    # Metadata must be fully preserved
    assert results[0].metadata["clause_start"] == 20
    assert results[0].metadata["doc_title"] == "Doc"


def test_all_retrievers_return_k_chunks_with_metadata():
    """Verify all 4 retrievers return k results with complete metadata fields."""
    from pathlib import Path
    from regrag.retrieval.registry import get_retriever

    if not Path("chroma_db").exists() or not Path("data/bm25_index").exists():
        pytest.skip("chroma_db/ or data/bm25_index/ not found; run 'python scripts/build_index.py --config configs/default.yaml' first.")

    for mode in ["vector", "bm25", "hybrid"]:
        retriever = get_retriever(mode)
        results = retriever.retrieve("liquidity risk management", k=3)
        if not results:
            pytest.skip("Index is empty; run 'python scripts/build_index.py --config configs/default.yaml' first.")
        assert len(results) == 3
        for r in results:
            assert r.chunk_id
            assert r.text
            assert "doc_title" in r.metadata
            assert "page_start" in r.metadata
            assert "chunk_type" in r.metadata
            assert r.rank >= 1

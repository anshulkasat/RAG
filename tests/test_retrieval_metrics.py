import math
import pytest
from regrag.evaluation.retrieval_metrics import (
    compute_reciprocal_rank,
    compute_recall_at_k,
    compute_ndcg_at_k,
    compute_all_clauses_covered_at_k,
    bootstrap_ci,
    evaluate_retrieval_run,
)


def test_hand_computed_reciprocal_rank():
    assert compute_reciprocal_rank([True, False, False]) == 1.0
    assert compute_reciprocal_rank([False, True, False]) == 0.5
    assert pytest.approx(compute_reciprocal_rank([False, False, True]), 1e-5) == 1.0 / 3.0
    assert compute_reciprocal_rank([False, False, False]) == 0.0


def test_hand_computed_recall_at_k():
    hits = [False, True, False, False]
    assert compute_recall_at_k(hits, k=1) == 0.0
    assert compute_recall_at_k(hits, k=2) == 1.0
    assert compute_recall_at_k(hits, k=3) == 1.0
    assert compute_recall_at_k([False, False], k=2) == 0.0


def test_hand_computed_ndcg_at_k():
    # Perfect ranking: top 2 are hits
    perfect_hits = [True, True, False]
    assert pytest.approx(compute_ndcg_at_k(perfect_hits, total_relevant=2, k=2), 1e-5) == 1.0

    # Hand computation for hits = [True, False, True], total_relevant = 2, k = 3
    # DCG@3 = 1 / log2(2) + 0 + 1 / log2(4) = 1.0 + 0.5 = 1.5
    # IDCG@3 = 1 / log2(2) + 1 / log2(3) = 1.0 + 1.0 / 1.584962500721156 = 1.6309297535714573
    # nDCG = 1.5 / 1.6309297535714573 = 0.9197207891
    hits = [True, False, True]
    expected_dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    expected_ndcg = expected_dcg / expected_idcg
    assert pytest.approx(compute_ndcg_at_k(hits, total_relevant=2, k=3), 1e-5) == expected_ndcg

    # No hits -> 0.0
    assert compute_ndcg_at_k([False, False], total_relevant=2, k=2) == 0.0


def test_hand_computed_all_clauses_covered():
    chunks = [
        {"doc_id": "doc1", "clause_start": 1, "clause_end": 2, "chunk_type": "body"},
        {"doc_id": "doc1", "clause_start": 3, "clause_end": 5, "chunk_type": "body"},
    ]
    # Gold needs clauses 1, 2, 4
    gold = {"doc_id": "doc1", "clauses": [1, 2, 4], "pages": [1]}

    # At k=1: only chunk 1 is included, covering {1, 2}. Missing 4 -> 0.0
    assert compute_all_clauses_covered_at_k(chunks, gold, k=1) == 0.0

    # At k=2: both chunks included, covering {1, 2, 4}. All covered -> 1.0
    assert compute_all_clauses_covered_at_k(chunks, gold, k=2) == 1.0


def test_hand_computed_bootstrap_ci():
    # Constant values must yield exact mean with zero-width CI
    vals = [0.8, 0.8, 0.8, 0.8]
    mean, lo, hi = bootstrap_ci(vals, n_resamples=100, seed=42)
    assert pytest.approx(mean, 1e-5) == 0.8
    assert pytest.approx(lo, 1e-5) == 0.8
    assert pytest.approx(hi, 1e-5) == 0.8

    # Varied values: mean 0.5, bounds strictly inside [0.0, 1.0]
    vals2 = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    mean2, lo2, hi2 = bootstrap_ci(vals2, n_resamples=1000, seed=42)
    assert pytest.approx(mean2, 1e-5) == 0.5
    assert 0.0 < lo2 <= 0.5 <= hi2 < 1.0


def test_evaluate_retrieval_run_structure():
    mock_run = [
        {
            "id": "q1",
            "question_type": "exact_term",
            "hits": [True, False, False, False],
            "total_relevant": 1,
            "latency_ms": 10.0,
        },
        {
            "id": "q2",
            "question_type": "multi_clause",
            "hits": [False, True, False, False],
            "total_relevant": 2,
            "all_clauses_covered_at_k": {1: 0.0, 3: 1.0, 5: 1.0, 10: 1.0},
            "latency_ms": 20.0,
        },
    ]
    res = evaluate_retrieval_run(mock_run, k_values=(1, 3, 5, 10), seed=42)
    assert "overall" in res
    assert "by_question_type" in res
    assert res["overall"]["n_questions"] == 2
    assert "recall@1" in res["overall"]
    assert "mrr" in res["overall"]
    assert "ndcg@1" in res["overall"]
    assert res["overall"]["latency_p50_ms"] == 15.0


def test_ndcg_never_exceeds_one_with_multiple_relevant_chunks():
    """Verify nDCG@10 <= 1.0 when multiple relevant chunks appear in top 10."""
    # Suppose 5 relevant chunks exist in the index, and 4 of them are in top 10
    hits = [True, False, True, True, False, False, True, False, False, False]
    ndcg = compute_ndcg_at_k(hits, total_relevant=5, k=10)
    assert 0.0 < ndcg <= 1.0

    # Suppose 15 relevant chunks exist in the index, and all top 10 are hits (capped at k=10)
    all_hits = [True] * 10
    ndcg_perfect = compute_ndcg_at_k(all_hits, total_relevant=15, k=10)
    assert pytest.approx(ndcg_perfect, 1e-6) == 1.0

import pytest
from regrag.evaluation.relevance import (
    is_chunk_relevant,
    is_chunk_relevant_to_question,
    get_relevant_clauses_covered,
)


def test_single_clause_body_chunk_match():
    chunk = {
        "doc_id": "test_file",
        "clause_start": 4,
        "clause_end": 4,
        "chunk_type": "body",
        "page_start": 8,
        "page_end": 8,
    }
    gold = {"doc_id": "test_file", "clauses": [4], "pages": [8], "annex": False}
    assert is_chunk_relevant(chunk, gold) is True


def test_multi_clause_body_chunk_contains_gold():
    # Multi-clause chunk covering clauses 6 to 14
    chunk = {
        "doc_id": "test_file",
        "clause_start": 6,
        "clause_end": 14,
        "chunk_type": "body",
        "page_start": 9,
        "page_end": 10,
    }
    # Gold clause 8 falls within [6, 14]
    gold = {"doc_id": "test_file", "clauses": [8], "pages": [9], "annex": False}
    assert is_chunk_relevant(chunk, gold) is True

    # Gold clause 6 (boundary start)
    gold_start = {"doc_id": "test_file", "clauses": [6], "pages": [9], "annex": False}
    assert is_chunk_relevant(chunk, gold_start) is True

    # Gold clause 14 (boundary end)
    gold_end = {"doc_id": "test_file", "clauses": [14], "pages": [10], "annex": False}
    assert is_chunk_relevant(chunk, gold_end) is True


def test_multi_clause_body_chunk_outside_gold():
    chunk = {
        "doc_id": "test_file",
        "clause_start": 6,
        "clause_end": 14,
        "chunk_type": "body",
        "page_start": 9,
        "page_end": 10,
    }
    # Clause 5 is below range
    gold_low = {"doc_id": "test_file", "clauses": [5], "pages": [8], "annex": False}
    assert is_chunk_relevant(chunk, gold_low) is False

    # Clause 15 is above range
    gold_high = {"doc_id": "test_file", "clauses": [15], "pages": [10], "annex": False}
    assert is_chunk_relevant(chunk, gold_high) is False


def test_doc_id_mismatch_fails():
    chunk = {
        "doc_id": "test_file_diff",
        "clause_start": 6,
        "clause_end": 14,
        "chunk_type": "body",
        "page_start": 9,
        "page_end": 10,
    }
    gold = {"doc_id": "test_file", "clauses": [6], "pages": [9], "annex": False}
    assert is_chunk_relevant(chunk, gold) is False


def test_annex_page_overlap():
    annex_chunk = {
        "doc_id": "test_file",
        "clause_start": None,
        "clause_end": None,
        "chunk_type": "annex",
        "page_start": 107,
        "page_end": 110,
    }
    gold_hit = {"doc_id": "test_file", "clauses": [], "pages": [108], "annex": True}
    assert is_chunk_relevant(annex_chunk, gold_hit) is True

    gold_miss = {"doc_id": "test_file", "clauses": [], "pages": [120], "annex": True}
    assert is_chunk_relevant(annex_chunk, gold_miss) is False


def test_multi_clause_coverage_helper():
    chunks = [
        {"doc_id": "test_file", "clause_start": 6, "clause_end": 8, "chunk_type": "body"},
        {"doc_id": "test_file", "clause_start": 12, "clause_end": 14, "chunk_type": "body"},
    ]
    gold = {"doc_id": "test_file", "clauses": [6, 7, 10, 13], "pages": [9, 10], "annex": False}
    covered = get_relevant_clauses_covered(chunks, gold)
    # Chunks cover 6, 7 (from chunk 1) and 13 (from chunk 2). Clause 10 is missing.
    assert covered == {6, 7, 13}


def test_clause_4_page_overlap_required_for_body_hit():
    """Body chunk must match BOTH clause range AND page overlap.
    
    Clause 4 spans multiple chunks/pages:
    - Chunk 1 ('Business Day' etc.): clause_start=4, clause_end=4, page_start=6, page_end=7
    - Chunk 2 ('Unencumbered' etc.): clause_start=4, clause_end=4, page_start=8, page_end=8
    For the 'unencumbered' question (gold clause=4, gold page=8):
    - Chunk 1 must NOT be a hit (page_end=7 < 8)
    - Chunk 2 MUST be a hit (page_start=8 <= 8 <= page_end=8)
    """
    business_day_chunk = {
        "doc_id": "test_file",
        "clause_start": 4,
        "clause_end": 4,
        "chunk_type": "body",
        "page_start": 6,
        "page_end": 7,
    }
    unencumbered_chunk = {
        "doc_id": "test_file",
        "clause_start": 4,
        "clause_end": 4,
        "chunk_type": "body",
        "page_start": 8,
        "page_end": 8,
    }
    gold_unencumbered = {"doc_id": "test_file", "clauses": [4], "pages": [8], "annex": False}

    assert is_chunk_relevant(business_day_chunk, gold_unencumbered) is False
    assert is_chunk_relevant(unencumbered_chunk, gold_unencumbered) is True

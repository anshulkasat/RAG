import sys
from pathlib import Path
import pytest

# Ensure src in sys.path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from regrag.ingestion.loader import DocumentPage, load_pdf
from regrag.ingestion.chunker import chunk_document, parse_document_into_clauses
from regrag.generation.pipeline import RAGPipeline
from regrag.retrieval.base import RetrievedChunk


def test_clause_boundary_no_chunk_crosses_chapter():
    """Verify that no chunk contains text crossing Chapter boundaries."""
    pages = [
        DocumentPage(
            doc_id="doc1",
            doc_title="Doc Title",
            page_number=1,
            text="Chapter I – Preliminary\n1. Short title.\n2. Applicability.",
            source_path="dummy.pdf",
        ),
        DocumentPage(
            doc_id="doc1",
            doc_title="Doc Title",
            page_number=2,
            text="Chapter II – Role of the Board\n3. The Board shall oversee liquidity.",
            source_path="dummy.pdf",
        ),
    ]
    chunks = chunk_document(pages, chunk_size=512)
    assert len(chunks) >= 2
    for c in chunks:
        # If chunk is from Chapter I, it must not contain Chapter II text
        if c.chapter == "Chapter I – Preliminary":
            assert "Chapter II" not in c.text
            assert "The Board shall oversee" not in c.text
        elif c.chapter == "Chapter II – Role of the Board":
            assert "Chapter I" not in c.text
            assert "Short title" not in c.text


def test_stable_id_deterministic():
    """Verify that chunk IDs are stable across multiple runs."""
    pages = [
        DocumentPage(
            doc_id="doc1",
            doc_title="Doc Title",
            page_number=1,
            text="Chapter I – Preliminary\n1. First clause is very clear.\n2. Second clause is concise.",
            source_path="dummy.pdf",
        )
    ]
    chunks_run1 = chunk_document(pages, chunk_size=512)
    chunks_run2 = chunk_document(pages, chunk_size=512)

    ids1 = [c.chunk_id for c in chunks_run1]
    ids2 = [c.chunk_id for c in chunks_run2]
    assert ids1 == ids2
    assert "doc1_cl0001_00" in ids1[0]


def test_sentence_boundary_split_large_clause():
    """Verify that large clauses are split strictly at sentence boundaries with sentence overlap."""
    long_clause = (
        "10. The first sentence establishes the initial rule. "
        "The second sentence outlines the detailed obligations for compliance. "
        "The third sentence specifies the reporting frequency and documentation requirements. "
        "The fourth sentence concludes with the review cycle."
    )
    pages = [
        DocumentPage(
            doc_id="doc1",
            doc_title="Doc Title",
            page_number=1,
            text=f"Chapter I – Preliminary\n{long_clause}",
            source_path="dummy.pdf",
        )
    ]
    # Use very small chunk_size to force sentence splitting
    chunks = chunk_document(pages, chunk_size=20, overlap_sentences=1)
    assert len(chunks) > 1
    for c in chunks:
        # Every chunk should end with terminal punctuation
        assert c.text.strip()[-1] in {".", "!", "?"}
        # Every chunk should start with uppercase or clause number
        assert c.text.strip()[0].isupper() or c.text.strip()[:2].isdigit()


def test_build_twice_idempotency(tmp_path):
    """Verify that chunking a document twice produces identical chunk counts and contents."""
    pages = [
        DocumentPage(
            doc_id="test",
            doc_title="Test Title",
            page_number=1,
            text="Chapter I – Preliminary\n1. Applicability clause.\n2. Definitions clause.",
            source_path="dummy.pdf",
        )
    ]
    c1 = chunk_document(pages, chunk_size=512)
    c2 = chunk_document(pages, chunk_size=512)
    assert len(c1) == len(c2)
    for a, b in zip(c1, c2):
        assert a.chunk_id == b.chunk_id
        assert a.text == b.text
        assert a.token_count == b.token_count


class MockRetrieverBelowThreshold:
    def retrieve(self, query: str, k: int = 5):
        # Return a chunk with score below provisional 0.55 threshold
        return [
            RetrievedChunk(
                chunk_id="c1",
                text="Irrelevant text about gardening.",
                metadata={"doc_title": "Test Doc", "page_start": 1, "page_end": 1},
                score=0.40,
                rank=1,
            )
        ]


class MockLLMShouldNotBeCalled:
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        raise AssertionError("LLM generate was called when score was below threshold!")


def test_abstention_pre_llm_gate():
    """Verify that when top retrieval score is below threshold, the pipeline abstains immediately without calling LLM."""
    retriever = MockRetrieverBelowThreshold()
    llm = MockLLMShouldNotBeCalled()
    pipeline = RAGPipeline(retriever=retriever, llm_client=llm, retrieval_mode="vector")
    pipeline.min_score = 0.55

    response = pipeline.answer("What is the capital of France?")
    assert response.abstained is True
    assert "do not have enough information" in response.answer.lower()
    assert response.citations == []
    assert response.latency_ms.get("generation") == 0.0


def test_real_chunks_metadata_integrity():
    """Verify metadata integrity on the real data/processed/chunks.jsonl (Part A5)."""
    import json
    chunks_path = Path("data/processed/chunks.jsonl")
    if not chunks_path.exists():
        pytest.skip("data/processed/chunks.jsonl not found; run 'python scripts/build_index.py --config configs/default.yaml' first.")

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    assert len(chunks) > 0
    body_chunks = [c for c in chunks if c["chunk_type"] == "body"]

    # 1. No null clause_end in body chunks
    for c in body_chunks:
        assert c.get("clause_end") is not None, f"Body chunk {c['chunk_id']} has null clause_end"
        assert c.get("clause_start") is not None, f"Body chunk {c['chunk_id']} has null clause_start"

    # 2. clause_start <= clause_end
    for c in body_chunks:
        assert c["clause_start"] <= c["clause_end"], f"Body chunk {c['chunk_id']} has start {c['clause_start']} > end {c['clause_end']}"

    # 3. No chunk under 60 tokens
    for c in chunks:
        assert c["token_count"] >= 60, f"Chunk {c['chunk_id']} has {c['token_count']} < 60 tokens"

    # 4. No heading repeated across different chapters for different clause ranges
    for c in body_chunks:
        chap = c.get("chapter")
        heading = c.get("section_heading")
        if heading and heading not in ("A. Introduction", "A. Objective"):
            other_chaps = {other.get("chapter") for other in body_chunks if other.get("section_heading") == heading}
            assert other_chaps == {chap}, f"Heading '{heading}' repeated across different chapters: {other_chaps}"

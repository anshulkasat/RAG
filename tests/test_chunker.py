import pytest
from regrag.ingestion.chunker import chunk_document, count_tokens
from regrag.ingestion.loader import DocumentPage


def test_chunk_document_basic_and_metadata():
    pages = [
        DocumentPage(
            doc_id="rbi_circular_01",
            doc_title="RBI Master Direction on Digital Lending",
            page_number=1,
            text=(
                "CHAPTER I - PRELIMINARY\n\n"
                "1. Short title and commencement.\n"
                "These Directions shall be called the Reserve Bank of India (Digital Lending) Directions, 2022.\n\n"
                "2. Applicability and scope.\n"
                "These Directions are applicable to all Commercial Banks, Primary (Urban) Co-operative Banks, "
                "State Co-operative Banks, Central Co-operative Banks; and Non-Banking Financial Companies."
            ),
            source_path="data/raw/rbi_01.pdf",
        ),
        DocumentPage(
            doc_id="rbi_circular_01",
            doc_title="RBI Master Direction on Digital Lending",
            page_number=2,
            text=(
                "CHAPTER II - GUIDELINES\n\n"
                "3. Customer Protection Measures.\n"
                "Regulated Entities shall ensure that any fee, charge, etc., payable to Lending Service Providers "
                "are paid directly by them and are not charged directly from the borrower."
            ),
            source_path="data/raw/rbi_01.pdf",
        ),
    ]

    chunks = chunk_document(pages, chunk_size=100, chunk_overlap=20)

    # 1. Non-empty chunks
    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk.text.strip() != ""
        assert chunk.token_count > 0
        assert chunk.chunk_id.startswith("rbi_circular_01_")
        assert chunk.doc_id == "rbi_circular_01"
        assert chunk.doc_title == "RBI Master Direction on Digital Lending"
        assert chunk.page_start >= 1
        assert chunk.page_end >= chunk.page_start
        # Token count within bounds
        assert chunk.token_count <= 100


def test_chunker_handles_large_paragraphs_with_overlap():
    large_text = "This is a detailed regulatory compliance requirement statement. " * 50
    pages = [
        DocumentPage(
            doc_id="doc_large",
            doc_title="Large Document",
            page_number=1,
            text=large_text,
            source_path="dummy.pdf",
        )
    ]

    chunks = chunk_document(pages, chunk_size=50, chunk_overlap=10)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.token_count <= 55  # allowed boundary
        assert len(chunk.text) > 0

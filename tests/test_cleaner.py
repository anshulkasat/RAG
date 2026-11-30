import pytest
from regrag.ingestion.cleaner import clean_text_common, remove_repeated_headers_footers
from regrag.ingestion.loader import DocumentPage


def test_clean_text_hyphenation():
    raw_text = "The Reserve Bank of India has issued direc-\ntion on digital lending platforms."
    cleaned = clean_text_common(raw_text)
    assert "direction" in cleaned
    assert "direc-\ntion" not in cleaned


def test_clean_text_whitespace_normalization():
    raw_text = "Clause  1.1    Definitions \t and scope.\n\n\n\n\nSection 2."
    cleaned = clean_text_common(raw_text)
    assert "Clause 1.1 Definitions and scope." in cleaned
    assert "\n\n\n" not in cleaned


def test_remove_repeated_headers_and_footers():
    header_text = "RESERVE BANK OF INDIA - REGULATORY DIRECTIVE 2024"
    footer_text = "Confidential - For Internal and Regulated Entity Use Only"

    pages = [
        DocumentPage(
            doc_id="test_doc",
            doc_title="Test Directive",
            page_number=1,
            text=f"{header_text}\n\nSection 1: Introduction and background.\nPage 1\n{footer_text}",
            source_path="test.pdf",
        ),
        DocumentPage(
            doc_id="test_doc",
            doc_title="Test Directive",
            page_number=2,
            text=f"{header_text}\n\nSection 2: Minimum capital adequacy ratios.\nPage 2\n{footer_text}",
            source_path="test.pdf",
        ),
        DocumentPage(
            doc_id="test_doc",
            doc_title="Test Directive",
            page_number=3,
            text=f"{header_text}\n\nSection 3: Reporting requirements.\nPage 3\n{footer_text}",
            source_path="test.pdf",
        ),
        DocumentPage(
            doc_id="test_doc",
            doc_title="Test Directive",
            page_number=4,
            text=f"{header_text}\n\nSection 4: Penalties and compliance timeline.\nPage 4\n{footer_text}",
            source_path="test.pdf",
        ),
    ]

    cleaned_pages = remove_repeated_headers_footers(pages, frequency_threshold=0.5, min_pages=3)
    assert len(cleaned_pages) == 4

    for cp in cleaned_pages:
        assert header_text not in cp.text
        assert footer_text not in cp.text
        assert "Page " not in cp.text

    # Real content should remain intact
    assert "Section 1: Introduction and background." in cleaned_pages[0].text
    assert "Section 2: Minimum capital adequacy ratios." in cleaned_pages[1].text
    assert "Section 3: Reporting requirements." in cleaned_pages[2].text
    assert "Section 4: Penalties and compliance timeline." in cleaned_pages[3].text

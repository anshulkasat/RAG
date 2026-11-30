from __future__ import annotations

import re
from collections import Counter
from typing import List, Sequence
from regrag.ingestion.loader import DocumentPage


def clean_text_common(text: str) -> str:
    """Normalize whitespace and fix hyphenated line breaks in a block of text.

    - Replaces hyphenated line breaks (e.g., 'regula-\\ntion' -> 'regulation').
    - Converts multiple inline spaces/tabs to a single space.
    - Preserves logical paragraph breaks while collapsing 3+ newlines to 2.
    """
    if not text:
        return ""

    # Fix hyphenated words broken across lines: e.g. "direc-\ntion" -> "direction"
    # Conservative regex: word character followed by hyphen, newline, and word character
    text = re.sub(r"(\b\w+)-\s*\n\s*(\w+\b)", r"\1\2", text)

    # Normalize carriage returns and weird unicode whitespaces
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\xa0\u200b\u200c\u200d]", " ", text)

    # Clean trailing whitespaces per line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    # Join lines back
    text = "\n".join(lines)

    # Collapse excessive vertical whitespace (3 or more newlines become 2)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def remove_repeated_headers_footers(
    pages: Sequence[DocumentPage],
    frequency_threshold: float = 0.4,
    min_pages: int = 3,
) -> List[DocumentPage]:
    """Detect and remove lines that repeat across many pages (e.g. headers, footers, page numbers).

    Conservative behavior:
    - Never delete short text if document is very short (< min_pages).
    - Detect candidate header lines (first 3 non-empty lines) and footer lines (last 3 non-empty lines).
    - If a candidate line appears in >= frequency_threshold fraction of pages, strip it.
    - Also strip isolated standalone page numbers like "Page 3", "- 4 -", or just "4" at the very top or bottom.

    Args:
        pages: List of DocumentPage for a single document.
        frequency_threshold: Proportion of pages a line must appear in to be considered header/footer.
        min_pages: Minimum number of pages before applying frequency-based filtering.

    Returns:
        New list of DocumentPage with headers/footers removed and text cleaned.
    """
    if not pages:
        return []

    # If document has fewer than min_pages, just normalize whitespace and remove standalone page numbers
    if len(pages) < min_pages:
        cleaned_pages = []
        for p in pages:
            lines = [l.strip() for l in p.text.split("\n") if l.strip()]
            filtered_lines = []
            for idx, l in enumerate(lines):
                # Check for obvious standalone page number at first or last line
                if (idx == 0 or idx == len(lines) - 1) and re.match(
                    r"^(page\s+\d+(\s+of\s+\d+)?|-?\s*\d+\s*-?)$", l, re.IGNORECASE
                ):
                    continue
                filtered_lines.append(l)
            cleaned_text = clean_text_common("\n".join(filtered_lines))
            cleaned_pages.append(
                DocumentPage(
                    doc_id=p.doc_id,
                    doc_title=p.doc_title,
                    page_number=p.page_number,
                    text=cleaned_text,
                    source_path=p.source_path,
                )
            )
        return cleaned_pages

    # Count occurrences of lines appearing in top 3 or bottom 3 lines of each page
    header_counter = Counter()
    footer_counter = Counter()

    for p in pages:
        lines = [l.strip() for l in p.text.split("\n") if l.strip()]
        if not lines:
            continue
        top_candidates = lines[:3]
        bottom_candidates = lines[-3:] if len(lines) >= 3 else lines

        for line in set(top_candidates):
            if len(line) < 120:  # Headers are rarely paragraphs
                header_counter[line] += 1
        for line in set(bottom_candidates):
            if len(line) < 120:  # Footers are rarely paragraphs
                footer_counter[line] += 1

    total_pages = len(pages)
    threshold_count = max(2, int(total_pages * frequency_threshold))

    repeated_headers = {line for line, count in header_counter.items() if count >= threshold_count}
    repeated_footers = {line for line, count in footer_counter.items() if count >= threshold_count}

    cleaned_pages = []
    for p in pages:
        lines = [l.strip() for l in p.text.split("\n") if l.strip()]
        if not lines:
            cleaned_pages.append(
                DocumentPage(
                    doc_id=p.doc_id,
                    doc_title=p.doc_title,
                    page_number=p.page_number,
                    text="",
                    source_path=p.source_path,
                )
            )
            continue

        # Filter lines
        kept_lines = []
        n_lines = len(lines)
        for idx, line in enumerate(lines):
            # Check if line matches repeated header in top region
            if idx < 4 and line in repeated_headers:
                continue
            # Check if line matches repeated footer in bottom region
            if idx >= n_lines - 4 and line in repeated_footers:
                continue
            # Standalone page number pattern at edges
            if (idx == 0 or idx >= n_lines - 2) and re.match(
                r"^(page\s+\d+(\s+of\s+\d+)?|-?\s*\d+\s*-?)$", line, re.IGNORECASE
            ):
                continue
            kept_lines.append(line)

        cleaned_text = clean_text_common("\n".join(kept_lines))
        cleaned_pages.append(
            DocumentPage(
                doc_id=p.doc_id,
                doc_title=p.doc_title,
                page_number=p.page_number,
                text=cleaned_text,
                source_path=p.source_path,
            )
        )

    return cleaned_pages

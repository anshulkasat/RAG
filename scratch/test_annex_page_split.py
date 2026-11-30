import sys
sys.path.insert(0, "src")

import re
from typing import List, Optional, Sequence
from regrag.ingestion.loader import load_pdf, DocumentPage
from regrag.ingestion.cleaner import remove_repeated_headers_footers
from regrag.ingestion.chunker import ClauseUnit, Chunk, get_tokenizer, count_tokens, split_into_sentences, get_clause_range_from_text

pages = load_pdf("data/raw/test_file.pdf")
cleaned = remove_repeated_headers_footers(pages)

re_chapter = re.compile(r"^Chapter\s+([IVXLCDM0-9]+)\s*[:–-]\s*(.+)$", re.I)
re_annex = re.compile(r"^(Annex(?:ure)?\s*[-–:]?\s*[IVXLCDM0-9]+|BLR-\d+)\s*[:–-]?\s*(.*)$", re.I)
re_section = re.compile(r"^[A-Z](?:\.\d+)?\.\s+([A-Za-z0-9 ,/–\-'’\"“”()]+)$")

def parse_document_into_clauses_annex_page(pages: Sequence[DocumentPage]) -> List[ClauseUnit]:
    if not pages:
        return []

    clause_units: List[ClauseUnit] = []
    current_chapter: Optional[str] = None
    current_section_heading: Optional[str] = None
    pending_section_heading: Optional[str] = None
    current_chunk_type = "body"
    current_annex_title: Optional[str] = None

    expected_clause_num = 1
    current_clause_num: Optional[int] = None
    current_clause_lines: List[str] = []
    current_clause_p_start = 1
    current_clause_p_end = 1
    preamble_lines: List[str] = []

    def flush_current_clause():
        nonlocal current_clause_lines, current_clause_num
        text = "\n\n".join(current_clause_lines).strip()
        if text:
            clause_units.append(
                ClauseUnit(
                    clause_num=current_clause_num,
                    chapter=current_chapter if current_chunk_type == "body" else "Annexes",
                    section_heading=current_section_heading,
                    chunk_type=current_chunk_type,
                    page_start=current_clause_p_start,
                    page_end=current_clause_p_end,
                    text=text,
                )
            )
        current_clause_lines = []

    for page in pages:
        p_num = page.page_number
        lines = [l.strip() for l in page.text.split("\n") if l.strip()]

        # If in annex mode and page changed, flush current annex page so annex chunks break at page boundaries!
        if current_chunk_type == "annex" and current_clause_lines and p_num > current_clause_p_end:
            flush_current_clause()
            current_clause_p_start = p_num
            current_clause_p_end = p_num

        i = 0
        while i < len(lines):
            line = lines[i]

            # 1. Skip Table of Contents lines
            if re.search(r"\.{3,}", line) or "Table of Contents" in line:
                i += 1
                continue

            # 2. Check Annex transition (Annexes appear on page 107+)
            m_annex = re_annex.match(line)
            if m_annex and p_num >= 107:
                flush_current_clause()
                current_chunk_type = "annex"
                current_annex_title = line
                current_chapter = "Annexes"
                current_section_heading = line
                pending_section_heading = None
                current_clause_num = None
                current_clause_p_start = p_num
                current_clause_p_end = p_num
                current_clause_lines.append(line)
                i += 1
                continue

            # In Annex mode
            if current_chunk_type == "annex":
                current_clause_lines.append(line)
                current_clause_p_end = p_num
                i += 1
                continue

            # 3. Check Chapter transition in body
            m_chap = re_chapter.match(line)
            if m_chap and not re.search(r"\.{3,}", line):
                flush_current_clause()
                current_chapter = line
                current_section_heading = None
                pending_section_heading = None
                current_clause_num = None
                current_clause_p_start = p_num
                current_clause_p_end = p_num
                i += 1
                continue

            # 4. Check Section heading in body
            m_sec = re_section.match(line)
            if m_sec and len(line) < 120:
                pending_section_heading = line
                i += 1
                continue

            # 5. Check Clause numbering in body text
            m_cl_inline = re.match(r"^(\d+)\.\s+(.*)$", line)
            m_cl_standalone = re.match(r"^(\d+)\.$", line)

            detected_num = None
            clause_rest = ""

            if m_cl_standalone:
                detected_num = int(m_cl_standalone.group(1))
                clause_rest = ""
            elif m_cl_inline:
                detected_num = int(m_cl_inline.group(1))
                clause_rest = m_cl_inline.group(2)

            is_valid_clause = False
            if detected_num is not None and 1 <= detected_num <= 300:
                if detected_num == expected_clause_num or (
                    0 < detected_num - expected_clause_num <= 2
                ):
                    is_valid_clause = True

            if is_valid_clause:
                flush_current_clause()
                current_clause_num = detected_num
                expected_clause_num = detected_num + 1

                if pending_section_heading:
                    current_section_heading = pending_section_heading
                    pending_section_heading = None

                current_clause_p_start = p_num
                current_clause_p_end = p_num

                if detected_num == 1 and preamble_lines:
                    current_clause_lines.extend(preamble_lines)
                    current_clause_p_start = 1

                if clause_rest:
                    current_clause_lines.append(f"{detected_num}. {clause_rest}")
                else:
                    if i + 1 < len(lines):
                        current_clause_lines.append(f"{detected_num}. {lines[i+1]}")
                        i += 1
                    else:
                        current_clause_lines.append(f"{detected_num}.")
                i += 1
                continue

            if current_clause_num is None:
                preamble_lines.append(line)
                i += 1
                continue

            current_clause_lines.append(line)
            current_clause_p_end = p_num
            i += 1

    if current_clause_num is None and preamble_lines:
        current_clause_lines = list(preamble_lines)
        preamble_lines = []

    flush_current_clause()
    return clause_units

units = parse_document_into_clauses_annex_page(cleaned)
annex_units = [u for u in units if u.chunk_type == "annex"]
print(f"Total units: {len(units)}, annex units: {len(annex_units)}")
for u in annex_units[:10]:
    print(f"  p{u.page_start}-p{u.page_end} (span {u.page_end-u.page_start+1}), toks={count_tokens(u.text)}, heading='{u.section_heading}'")

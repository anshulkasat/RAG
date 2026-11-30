from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence
import tiktoken
from regrag.ingestion.loader import DocumentPage

_TOKENIZER = None


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        try:
            _TOKENIZER = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _TOKENIZER = tiktoken.encoding_for_model("gpt-4o")
    return _TOKENIZER


def count_tokens(text: str) -> int:
    """Return number of tokens in text using tiktoken."""
    enc = get_tokenizer()
    return len(enc.encode(text, disallowed_special=()))


def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences cleanly without breaking abbreviations or numbering."""
    text = text.strip()
    if not text:
        return []

    pattern = re.compile(r'(?<=[.?!])\s+(?=[A-Z0-9"\'(])')
    raw_sentences = pattern.split(text)

    sentences: List[str] = []
    abbrevs = {
        "e.g.", "i.e.", "viz.", "etc.", "no.", "sl.", "p.", "pp.", "dr.", "mr.",
        "mrs.", "vs.", "al.", "co.", "ltd.", "inc.", "jan.", "feb.", "mar.", "apr.",
        "jun.", "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.", "rs.", "inr"
    }

    for s in raw_sentences:
        s = s.strip()
        if not s:
            continue
        # If preceding element is just clause numbering e.g. "1." or "22."
        if sentences and re.match(r"^\d+\.$", sentences[-1]):
            sentences[-1] = sentences[-1] + " " + s
        elif sentences and sentences[-1].split() and sentences[-1].split()[-1].lower() in abbrevs:
            sentences[-1] = sentences[-1] + " " + s
        else:
            sentences.append(s)

    return sentences


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    clause_start: Optional[int]
    clause_end: Optional[int]
    chapter: Optional[str]
    section_heading: Optional[str]
    chunk_type: str  # "body" or "annex"
    page_start: int
    page_end: int
    text: str
    token_count: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ClauseUnit:
    clause_num: Optional[int]  # None for preamble / unnumbered
    chapter: Optional[str]
    section_heading: Optional[str]
    chunk_type: str  # "body" or "annex"
    page_start: int
    page_end: int
    text: str


def get_clause_range_from_text(text: str, default_cl: Optional[int]) -> tuple[Optional[int], Optional[int]]:
    """Scan text for highest and lowest top-level clause numbers in range 1-300."""
    matches = re.findall(r"(?:^|\n)\s*(\d+)\.\s+", text)
    nums = [int(m) for m in matches if 1 <= int(m) <= 300]
    if nums:
        return min(nums), max(nums)
    if default_cl is not None and 1 <= default_cl <= 300:
        return default_cl, default_cl
    return None, None


def parse_document_into_clauses(pages: Sequence[DocumentPage]) -> List[ClauseUnit]:
    """Parse document pages into sequence-validated clause units and annex blocks."""
    if not pages:
        return []

    re_chapter = re.compile(r"^Chapter\s+([IVXLCDM0-9]+)\s*[:–-]\s*(.+)$", re.I)
    re_annex = re.compile(r"^(Annex(?:ure)?\s*[-–:]?\s*[IVXLCDM0-9]+|BLR-\d+)\s*[:–-]?\s*(.*)$", re.I)
    re_section = re.compile(r"^[A-Z](?:\.\d+)?\.\s+([A-Za-z0-9 ,/–\-'’\"“”()]+)$")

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

        # Break Annex units at page boundaries so annex chunks do not exceed 2 pages
        if current_chunk_type == "annex" and current_clause_lines and p_num > current_clause_p_end:
            flush_current_clause()
            current_clause_p_start = p_num
            current_clause_p_end = p_num

        i = 0
        while i < len(lines):
            line = lines[i]

            # 1. Skip Table of Contents lines (has dots or 'Table of Contents')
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
                current_section_heading = line  # Annex chunks get Annex title as heading
                pending_section_heading = None
                current_clause_num = None
                current_clause_p_start = p_num
                current_clause_p_end = p_num
                current_clause_lines.append(line)
                i += 1
                continue

            # In Annex mode, do not match chapters or lettered sub-headings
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
                current_section_heading = None  # Reset active heading at Chapter boundary
                pending_section_heading = None
                current_clause_num = None
                current_clause_p_start = p_num
                current_clause_p_end = p_num
                i += 1
                continue

            # 4. Check Section heading in body (e.g. "A. Responsibilities of the Board")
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

                # Attach preamble metadata to Clause 1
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

            # Regular body line / sub-item
            current_clause_lines.append(line)
            current_clause_p_end = p_num
            i += 1

    if current_clause_num is None and preamble_lines:
        current_clause_lines = list(preamble_lines)
        preamble_lines = []

    flush_current_clause()
    return clause_units


def chunk_document(
    pages: Sequence[DocumentPage],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    overlap_sentences: int = 1,
    exclude_annex: bool = False,
) -> List[Chunk]:
    """Structure-aware, clause-aware chunking for regulatory documents.

    Requirements:
    - Never cross a Chapter or Annex boundary.
    - Each chunk contains one or more whole clauses up to chunk_size tokens.
    - Sub-items stay with their parent clause.
    - Clauses exceeding chunk_size are split strictly at sentence boundaries with sentence overlap.
    - Chunk IDs derive from doc_id + clause_start + part index (e.g. doc_cl0022_00).
    - Stable, repeatable chunking without cross-run drift.
    """
    if not pages:
        return []

    doc_id = pages[0].doc_id
    doc_title = pages[0].doc_title
    enc = get_tokenizer()

    clause_units = parse_document_into_clauses(pages)
    if not clause_units:
        return []

    if exclude_annex:
        clause_units = [u for u in clause_units if u.chunk_type != "annex"]

    # Boundary grouping:
    # For body chunks: group by (chunk_type, chapter)
    # For annex chunks: group by (chunk_type, section_heading) so annexes don't merge across boundaries
    boundary_groups: List[List[ClauseUnit]] = []
    current_group: List[ClauseUnit] = []
    current_key = None

    for u in clause_units:
        key = (u.chunk_type, u.chapter if u.chunk_type == "body" else u.section_heading)
        if key != current_key:
            if current_group:
                boundary_groups.append(current_group)
            current_group = [u]
            current_key = key
        else:
            current_group.append(u)
    if current_group:
        boundary_groups.append(current_group)

    # Track seen chunk_ids to ensure 100% uniqueness
    seen_ids: dict[str, int] = {}

    def get_unique_id(base_id: str) -> str:
        if base_id not in seen_ids:
            seen_ids[base_id] = 0
            return base_id
        seen_ids[base_id] += 1
        return f"{base_id}_{seen_ids[base_id]:02d}"

    raw_chunks: List[Chunk] = []

    # Process each boundary group independently
    for group in boundary_groups:
        unit_idx = 0
        total_units = len(group)

        while unit_idx < total_units:
            unit = group[unit_idx]
            u_tokens = enc.encode(unit.text, disallowed_special=())

            # Case 1: Single unit exceeds chunk_size -> split at sentence boundaries
            if len(u_tokens) > chunk_size:
                sentences = split_into_sentences(unit.text)
                sent_tokens = [enc.encode(s, disallowed_special=()) for s in sentences]

                s_start = 0
                part_idx = 0
                total_sents = len(sentences)

                while s_start < total_sents:
                    accum_sents = [sentences[s_start]]
                    accum_toks = len(sent_tokens[s_start])
                    s_end = s_start + 1

                    while s_end < total_sents:
                        next_toks = len(sent_tokens[s_end])
                        if accum_toks + next_toks > chunk_size and len(accum_sents) >= 1:
                            break
                        accum_sents.append(sentences[s_end])
                        accum_toks += next_toks
                        s_end += 1

                    part_text = " ".join(accum_sents).strip()
                    cl_num = unit.clause_num
                    if unit.chunk_type == "annex":
                        prefix = f"annex_p{unit.page_start:04d}"
                    elif cl_num is not None:
                        prefix = f"cl{cl_num:04d}"
                    else:
                        prefix = "cl0001"

                    cid = get_unique_id(f"{doc_id}_{prefix}_{part_idx:02d}")
                    part_idx += 1

                    c_start, c_end = get_clause_range_from_text(part_text, unit.clause_num)
                    if unit.chunk_type == "body" and c_end is None:
                        c_end = unit.clause_num or 1
                    if unit.chunk_type == "body" and c_start is None:
                        c_start = unit.clause_num or 1

                    raw_chunks.append(
                        Chunk(
                            chunk_id=cid,
                            doc_id=doc_id,
                            doc_title=doc_title,
                            clause_start=c_start if unit.chunk_type == "body" else None,
                            clause_end=c_end if unit.chunk_type == "body" else None,
                            chapter=unit.chapter,
                            section_heading=unit.section_heading,
                            chunk_type=unit.chunk_type,
                            page_start=unit.page_start,
                            page_end=unit.page_end,
                            text=part_text,
                            token_count=len(enc.encode(part_text, disallowed_special=())),
                        )
                    )

                    if s_end >= total_sents:
                        break
                    # Overlap by whole sentences
                    s_start = max(s_start + 1, s_end - overlap_sentences)

                unit_idx += 1
                continue

            # Case 2: Pack multiple whole clauses up to chunk_size without crossing group boundary
            accum_units = [unit]
            accum_tokens = len(u_tokens)
            next_idx = unit_idx + 1

            while next_idx < total_units:
                next_unit = group[next_idx]
                next_tok_count = len(enc.encode(next_unit.text, disallowed_special=()))
                if accum_tokens + next_tok_count > chunk_size:
                    break
                accum_units.append(next_unit)
                accum_tokens += next_tok_count
                next_idx += 1

            chunk_text = "\n\n".join(u.text for u in accum_units).strip()
            cl_first = accum_units[0].clause_num

            if accum_units[0].chunk_type == "annex":
                cid = get_unique_id(f"{doc_id}_annex_p{accum_units[0].page_start:04d}_00")
            elif cl_first is not None:
                cid = get_unique_id(f"{doc_id}_cl{cl_first:04d}_00")
            else:
                cid = get_unique_id(f"{doc_id}_cl0001_00")

            c_start, c_end = get_clause_range_from_text(chunk_text, cl_first)
            if accum_units[0].chunk_type == "body":
                if c_start is None:
                    c_start = cl_first or 1
                if c_end is None:
                    c_end = accum_units[-1].clause_num or c_start

            raw_chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    clause_start=c_start if accum_units[0].chunk_type == "body" else None,
                    clause_end=c_end if accum_units[0].chunk_type == "body" else None,
                    chapter=accum_units[0].chapter,
                    section_heading=accum_units[0].section_heading,
                    chunk_type=accum_units[0].chunk_type,
                    page_start=accum_units[0].page_start,
                    page_end=accum_units[-1].page_end,
                    text=chunk_text,
                    token_count=len(enc.encode(chunk_text, disallowed_special=())),
                )
            )

            unit_idx = next_idx

    # Post-processing: Merge or drop chunks under 60 tokens (A3)
    # Merge any chunk under 60 tokens into adjacent chunk of same annex or chapter,
    # or drop it if it is only a title line.
    merged_count = 0
    dropped_count = 0
    final_chunks: List[Chunk] = []
    min_token_threshold = 60 if chunk_size >= 120 else max(1, chunk_size // 3)

    i = 0
    while i < len(raw_chunks):
        c = raw_chunks[i]
        if c.token_count < min_token_threshold:
            is_title_line = False
            lines = [l.strip() for l in c.text.split("\n") if l.strip()]
            if len(lines) <= 2 and (
                c.text.strip() == (c.section_heading or "").strip()
                or re.match(r"^(Annex(?:ure)?\s*[-–:]?\s*[IVXLCDM0-9]+|BLR-\d+)\s*[:–-]?\s*.*$", c.text.strip(), re.I)
                or len(c.text.strip()) < 30
            ):
                is_title_line = True

            if is_title_line:
                if i + 1 < len(raw_chunks) and raw_chunks[i + 1].chapter == c.chapter:
                    next_c = raw_chunks[i + 1]
                    next_c.text = f"{c.text}\n\n{next_c.text}"
                    next_c.token_count = len(enc.encode(next_c.text, disallowed_special=()))
                    next_c.page_start = min(c.page_start, next_c.page_start)
                    merged_count += 1
                else:
                    dropped_count += 1
                i += 1
                continue
            else:
                if (
                    final_chunks
                    and final_chunks[-1].chapter == c.chapter
                    and (final_chunks[-1].token_count + c.token_count <= max(chunk_size, 100) or chunk_size >= 120)
                ):
                    prev = final_chunks[-1]
                    prev.text = f"{prev.text}\n\n{c.text}"
                    prev.token_count = len(enc.encode(prev.text, disallowed_special=()))
                    prev.page_end = max(prev.page_end, c.page_end)
                    if c.clause_end is not None:
                        prev.clause_end = max(prev.clause_end or 0, c.clause_end)
                    merged_count += 1
                    i += 1
                    continue
                elif (
                    i + 1 < len(raw_chunks)
                    and raw_chunks[i + 1].chapter == c.chapter
                    and (raw_chunks[i + 1].token_count + c.token_count <= max(chunk_size, 100) or chunk_size >= 120)
                ):
                    nxt = raw_chunks[i + 1]
                    nxt.text = f"{c.text}\n\n{nxt.text}"
                    nxt.token_count = len(enc.encode(nxt.text, disallowed_special=()))
                    nxt.page_start = min(nxt.page_start, c.page_start)
                    if c.clause_start is not None:
                        nxt.clause_start = min(nxt.clause_start or 9999, c.clause_start)
                    merged_count += 1
                    i += 1
                    continue
                else:
                    final_chunks.append(c)
                    i += 1
                    continue
        else:
            final_chunks.append(c)
            i += 1

    return final_chunks


def write_chunks_to_jsonl(chunks: Sequence[Chunk], output_path: str | Path) -> None:
    """Write chunks to JSONL file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

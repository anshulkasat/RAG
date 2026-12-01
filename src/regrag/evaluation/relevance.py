from __future__ import annotations

from typing import Any, Dict, List, Sequence


def is_chunk_relevant(chunk_meta: Dict[str, Any], gold_entry: Dict[str, Any]) -> bool:
    """Evaluate whether a retrieved chunk is relevant to a specific gold entry.

    Hit Rule (Milestone 2 Spec Section 8.1):
    1. doc_id must match strictly: chunk_meta['doc_id'] == gold_entry['doc_id'].
    2. Annex condition:
       If chunk_meta.get('chunk_type') == 'annex' or gold_entry.get('annex') is True:
           Relevant if the chunk's page range [page_start, page_end] overlaps any gold page.
    3. Body condition:
       If chunk_meta.get('chunk_type') == 'body' and not gold_entry.get('annex'):
           Relevant if [clause_start, clause_end] contains any gold clause
           (i.e., clause_start <= g_cl <= clause_end) AND
           [page_start, page_end] overlaps any gold page
           (i.e., page_start <= g_p <= page_end).
    """
    chunk_doc = str(chunk_meta.get("doc_id", "")).strip()
    gold_doc = str(gold_entry.get("doc_id", "")).strip()
    if chunk_doc != gold_doc:
        return False

    is_annex = chunk_meta.get("chunk_type") == "annex" or bool(gold_entry.get("annex", False))

    if is_annex:
        c_p_start = chunk_meta.get("page_start")
        c_p_end = chunk_meta.get("page_end", c_p_start)
        gold_pages = gold_entry.get("pages", [])
        if c_p_start is None:
            return False
        for p in gold_pages:
            if c_p_start <= p <= c_p_end:
                return True
        return False
    else:
        c_cl_start = chunk_meta.get("clause_start")
        c_cl_end = chunk_meta.get("clause_end", c_cl_start)
        gold_clauses = gold_entry.get("clauses", [])
        if c_cl_start is None or c_cl_end is None:
            return False
        clause_match = any(c_cl_start <= cl <= c_cl_end for cl in gold_clauses)
        if not clause_match:
            return False

        c_p_start = chunk_meta.get("page_start")
        c_p_end = chunk_meta.get("page_end", c_p_start)
        gold_pages = gold_entry.get("pages", [])
        if c_p_start is None or c_p_end is None:
            return False
        return any(c_p_start <= p <= c_p_end for p in gold_pages)


def is_chunk_relevant_to_question(chunk_meta: Dict[str, Any], question_dict: Dict[str, Any]) -> bool:
    """Check if a chunk is relevant to any gold entry of a question."""
    gold_list = question_dict.get("gold", [])
    for gold in gold_list:
        if is_chunk_relevant(chunk_meta, gold):
            return True
    return False


def get_relevant_clauses_covered(chunk_metas: Sequence[Dict[str, Any]], gold_entry: Dict[str, Any]) -> set[int]:
    """Find all gold clauses from a gold entry that are covered by the retrieved chunks."""
    chunk_doc = str(gold_entry.get("doc_id", "")).strip()
    gold_clauses = set(gold_entry.get("clauses", []))
    covered = set()

    for cm in chunk_metas:
        if str(cm.get("doc_id", "")).strip() != chunk_doc:
            continue
        if cm.get("chunk_type") == "body":
            c_start = cm.get("clause_start")
            c_end = cm.get("clause_end", c_start)
            if c_start is not None and c_end is not None:
                for cl in gold_clauses:
                    if c_start <= cl <= c_end:
                        covered.add(cl)
    return covered

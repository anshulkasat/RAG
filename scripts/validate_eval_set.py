from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

# Add src to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from regrag.evaluation.relevance import is_chunk_relevant_to_question

ALLOWED_QUESTION_TYPES = {
    "exact_term",
    "paraphrase",
    "numeric",
    "definitional",
    "multi_clause",
    "annex_table",
}

ALLOWED_DIFFICULTIES = {"easy", "medium", "hard"}
ALLOWED_SPLITS = {"val", "test"}


def assign_stratified_splits(
    questions: List[Dict[str, Any]], val_ratio: float = 0.3, seed: int = 42
) -> List[Dict[str, Any]]:
    """Assign val/test 30/70 stratified by question_type using a fixed seed."""
    rng = random.Random(seed)
    by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in questions:
        q_type = q.get("question_type", "unknown")
        by_type[q_type].append(q)

    for q_type, q_list in by_type.items():
        rng.shuffle(q_list)
        n_val = max(1, round(len(q_list) * val_ratio)) if len(q_list) >= 2 else 0
        for i, q in enumerate(q_list):
            q["split"] = "val" if i < n_val else "test"

    return questions


def validate_eval_set(
    questions_file: str | Path,
    chunks_file: str | Path = "data/processed/chunks.jsonl",
    max_pages: int = 174,
    auto_assign_splits: bool = True,
) -> bool:
    q_path = Path(questions_file)
    c_path = Path(chunks_file)

    if not q_path.exists():
        print(f"Error: Questions file not found at {q_path}")
        return False

    if not c_path.exists():
        print(f"Error: Chunks file not found at {c_path}")
        return False

    # Load chunks
    chunks: List[Dict[str, Any]] = []
    with open(c_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))

    # Index available clauses per doc_id
    doc_clauses: Dict[str, Set[int]] = defaultdict(set)
    doc_pages: Dict[str, Set[int]] = defaultdict(set)
    for c in chunks:
        doc_id = c.get("doc_id", "")
        if c.get("chunk_type") == "body":
            c_start = c.get("clause_start")
            c_end = c.get("clause_end", c_start)
            if c_start is not None and c_end is not None:
                for cl in range(c_start, c_end + 1):
                    doc_clauses[doc_id].add(cl)
        p_start = c.get("page_start")
        p_end = c.get("page_end", p_start)
        if p_start is not None and p_end is not None:
            for p in range(p_start, p_end + 1):
                doc_pages[doc_id].add(p)

    # Load questions
    questions: List[Dict[str, Any]] = []
    with open(q_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                questions.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Line {idx}: Invalid JSON - {e}")
                return False

    errors: List[str] = []
    seen_ids: Set[str] = set()
    missing_split_count = 0

    for idx, q in enumerate(questions, start=1):
        q_id = q.get("id")

        # 1. Unique ID
        if not q_id:
            errors.append(f"Item #{idx}: Missing 'id' field.")
        elif q_id in seen_ids:
            errors.append(f"Item #{idx}: Duplicate id '{q_id}'.")
        else:
            seen_ids.add(q_id)

        # 2. Required fields
        for req in ["question", "question_type", "difficulty", "reference_answer", "gold"]:
            if req not in q or q[req] is None or (isinstance(q[req], str) and not q[req].strip()):
                errors.append(f"[{q_id}]: Missing required field '{req}'.")

        # 3. Allowed question_type
        q_type = q.get("question_type")
        if q_type not in ALLOWED_QUESTION_TYPES:
            errors.append(f"[{q_id}]: Invalid question_type '{q_type}'. Allowed: {sorted(ALLOWED_QUESTION_TYPES)}")

        # 4. Allowed difficulty
        diff = q.get("difficulty")
        if diff not in ALLOWED_DIFFICULTIES:
            errors.append(f"[{q_id}]: Invalid difficulty '{diff}'. Allowed: {sorted(ALLOWED_DIFFICULTIES)}")

        # 5. Split check
        split = q.get("split")
        if not split:
            missing_split_count += 1
        elif split not in ALLOWED_SPLITS:
            errors.append(f"[{q_id}]: Invalid split '{split}'. Allowed: {sorted(ALLOWED_SPLITS)}")

        # 6. Gold format and existence
        gold_list = q.get("gold", [])
        if not isinstance(gold_list, list) or len(gold_list) == 0:
            errors.append(f"[{q_id}]: 'gold' must be a non-empty list.")
        else:
            for g_idx, gold in enumerate(gold_list):
                doc_id = gold.get("doc_id")
                if not doc_id:
                    errors.append(f"[{q_id} gold#{g_idx}]: Missing 'doc_id'.")
                    continue

                clauses = gold.get("clauses", [])
                pages = gold.get("pages", [])
                is_annex = bool(gold.get("annex", False))

                # Check pages within PDF page count
                for p in pages:
                    if not (1 <= p <= max_pages):
                        errors.append(f"[{q_id} gold#{g_idx}]: Gold page {p} out of bounds (1-{max_pages}).")

                # Check body clauses exist in indexed chunks
                if not is_annex:
                    if not clauses:
                        errors.append(f"[{q_id} gold#{g_idx}]: Body gold must have at least one clause in 'clauses'.")
                    for cl in clauses:
                        if cl not in doc_clauses[doc_id]:
                            errors.append(f"[{q_id} gold#{g_idx}]: Gold clause {cl} not found in indexed chunks for doc '{doc_id}'.")

        # 7. Hit rule check: at least one chunk must match
        matched = False
        for c in chunks:
            if is_chunk_relevant_to_question(c, q):
                matched = True
                break
        if not matched:
            errors.append(f"[{q_id}]: No indexed chunk matches this question under the relevance hit rule!")

    # If split field missing on any question and auto_assign_splits is enabled
    # Do not write split fields to template files or example files
    is_template_file = "template" in q_path.name.lower() or any(
        q.get("id", "").startswith(("template", "EXAMPLE")) for q in questions
    )
    if missing_split_count > 0 and auto_assign_splits and not is_template_file:
        print(f"Notice: 'split' field missing on {missing_split_count} question(s). Assigning 30/70 val/test splits stratified by question_type...")
        questions = assign_stratified_splits(questions)
        with open(q_path, "w", encoding="utf-8") as f:
            for q in questions:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
        print(f"Updated {q_path} with stratified splits.")

    # Print Report
    print("=" * 60)
    print(f"EVALUATION SET VALIDATION REPORT: {q_path.name}")
    print("=" * 60)
    print(f"Total questions: {len(questions)}")
    print(f"Indexed chunks checked: {len(chunks)}")
    print(f"Errors found: {len(errors)}")
    print("-" * 60)

    if errors:
        print("PER-ERROR REPORT:")
        for err in errors:
            print(f"  - {err}")
        print("=" * 60)
        return False

    # Summary counts
    type_counts = Counter(q.get("question_type") for q in questions)
    split_counts = Counter(q.get("split") for q in questions)
    diff_counts = Counter(q.get("difficulty") for q in questions)

    print("COUNTS BY QUESTION TYPE:")
    for qt in sorted(ALLOWED_QUESTION_TYPES):
        print(f"  {qt:<15}: {type_counts.get(qt, 0)}")

    print("\nCOUNTS BY SPLIT:")
    for sp in sorted(ALLOWED_SPLITS):
        print(f"  {sp:<15}: {split_counts.get(sp, 0)}")

    print("\nCOUNTS BY DIFFICULTY:")
    for df in sorted(ALLOWED_DIFFICULTIES):
        print(f"  {df:<15}: {diff_counts.get(df, 0)}")

    print("=" * 60)
    print("ALL VALIDATION CHECKS PASSED!")
    print("=" * 60)
    return True


def main():
    parser = argparse.ArgumentParser(description="Validate regulatory evaluation questions set.")
    parser.add_argument(
        "--file",
        type=str,
        default="data/eval/questions_template.jsonl",
        help="Path to questions JSONL file.",
    )
    parser.add_argument(
        "--chunks",
        type=str,
        default="data/processed/chunks.jsonl",
        help="Path to processed chunks JSONL file.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=174,
        help="Max physical pages in PDF corpus (default: 174).",
    )
    parser.add_argument(
        "--assign-splits",
        action="store_true",
        default=True,
        help="Assign val/test 30/70 stratified splits if missing.",
    )
    args = parser.parse_args()

    success = validate_eval_set(
        questions_file=args.file,
        chunks_file=args.chunks,
        max_pages=args.max_pages,
        auto_assign_splits=args.assign_splits,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

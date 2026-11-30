from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from regrag.evaluation.relevance import is_chunk_relevant_to_question


def compare_modes(
    inspection_dir: str | Path = "results",
    modes: List[str] = None,
    output_file: Optional[str | Path] = None,
) -> None:
    if modes is None:
        modes = ["vector", "bm25", "hybrid", "hybrid_rerank"]

    insp_path = Path(inspection_dir)
    mode_data: Dict[str, Dict[str, Any]] = {}

    for m in modes:
        fpath = insp_path / f"per_question_{m}.jsonl"
        if not fpath.exists():
            continue
        data = {}
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    data[item["id"]] = item
        mode_data[m] = data

    if not mode_data:
        print("No per_question_<mode>.jsonl files found in results/ to compare.")
        return

    print("=" * 70)
    print("MODE COMPARISON & WIN/LOSS ANALYSIS")
    print("=" * 70)

    all_qids = sorted(list(set.union(*[set(d.keys()) for d in mode_data.values()])))
    print(f"Total questions evaluated across modes: {len(all_qids)}\n")

    # Win/loss comparisons
    pairs = [("vector", "bm25"), ("vector", "hybrid"), ("hybrid", "hybrid_rerank")]
    for m1, m2 in pairs:
        if m1 not in mode_data or m2 not in mode_data:
            continue
        m1_wins = []
        m2_wins = []
        ties = []

        for qid in all_qids:
            if qid not in mode_data[m1] or qid not in mode_data[m2]:
                continue
            item1 = mode_data[m1][qid]
            item2 = mode_data[m2][qid]

            hit1 = any(item1.get("hits", []))
            hit2 = any(item2.get("hits", []))

            # First hit rank
            rank1 = item1.get("hits", []).index(True) + 1 if hit1 else 999
            rank2 = item2.get("hits", []).index(True) + 1 if hit2 else 999

            if rank2 < rank1:
                m2_wins.append((qid, rank2, rank1))
            elif rank1 < rank2:
                m1_wins.append((qid, rank1, rank2))
            else:
                ties.append(qid)

        print(f"Comparison: {m2.upper()} vs {m1.upper()}:")
        print(f"  {m2.upper()} Wins: {len(m2_wins)} (higher rank / retrieved relevant when {m1} failed)")
        print(f"  {m1.upper()} Wins: {len(m1_wins)}")
        print(f"  Ties: {len(ties)}")
        if m2_wins:
            print(f"  Sample {m2} win questions: {[w[0] for w in m2_wins[:3]]}")
        print("-" * 70)


def main():
    parser = argparse.ArgumentParser(description="Compare retrieval mode win/loss performances.")
    parser.add_argument("--results-dir", type=str, default="results", help="Path to results directory.")
    args = parser.parse_args()
    compare_modes(inspection_dir=args.results_dir)


if __name__ == "__main__":
    main()

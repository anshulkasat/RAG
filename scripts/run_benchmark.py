from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add src to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from regrag.evaluation.run_benchmark import run_retrieval_benchmark


def main():
    parser = argparse.ArgumentParser(description="Run retrieval benchmark against evaluation questions.")
    parser.add_argument(
        "--mode",
        type=str,
        default="vector",
        help="Retrieval mode: vector (BM25, hybrid, hybrid_rerank in Milestone 3).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Split to evaluate: test, val, or all.",
    )
    parser.add_argument(
        "--questions",
        type=str,
        default=None,
        help="Path to questions file (defaults to data/eval/questions.jsonl or fallback to template).",
    )
    parser.add_argument(
        "--unanswerable",
        type=str,
        default="data/eval/unanswerable.jsonl",
        help="Path to unanswerable questions file.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Top-k chunks to retrieve per question (default: 10).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save benchmark results and artifacts.",
    )
    args = parser.parse_args()

    results = run_retrieval_benchmark(
        mode=args.mode,
        split=args.split,
        questions_file=args.questions,
        unanswerable_file=args.unanswerable,
        k=args.k,
        output_dir=args.output_dir,
    )

    overall = results.get("overall", {})
    if overall:
        print("\n" + "=" * 60)
        print(f"BENCHMARK SUMMARY [Mode: {args.mode.upper()}, Split: {args.split.upper()}]")
        print("=" * 60)
        print(f"Questions Evaluated: {overall.get('n_questions')}")
        print(f"Recall@1:  {overall.get('recall@1', {}).get('mean')} (95% CI: {overall.get('recall@1', {}).get('ci95')})")
        print(f"Recall@3:  {overall.get('recall@3', {}).get('mean')} (95% CI: {overall.get('recall@3', {}).get('ci95')})")
        print(f"Recall@5:  {overall.get('recall@5', {}).get('mean')} (95% CI: {overall.get('recall@5', {}).get('ci95')})")
        print(f"Recall@10: {overall.get('recall@10', {}).get('mean')} (95% CI: {overall.get('recall@10', {}).get('ci95')})")
        print(f"MRR:       {overall.get('mrr', {}).get('mean')} (95% CI: {overall.get('mrr', {}).get('ci95')})")
        print(f"nDCG@10:   {overall.get('ndcg@10', {}).get('mean')} (95% CI: {overall.get('ndcg@10', {}).get('ci95')})")
        print(f"Latency:   p50={overall.get('latency_p50_ms')}ms, p95={overall.get('latency_p95_ms')}ms")
        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

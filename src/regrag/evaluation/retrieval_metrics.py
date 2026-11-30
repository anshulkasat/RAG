from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from regrag.evaluation.relevance import get_relevant_clauses_covered


def compute_reciprocal_rank(hits: Sequence[bool]) -> float:
    """Compute Reciprocal Rank (1/rank) for binary hits array.

    Args:
        hits: Sequence of bools where hits[i] indicates whether item at rank i+1 was a hit.

    Returns:
        1 / (first_hit_rank_1_indexed) or 0.0 if no hits.
    """
    for idx, hit in enumerate(hits):
        if hit:
            return 1.0 / (idx + 1)
    return 0.0


def compute_recall_at_k(hits: Sequence[bool], k: int) -> float:
    """Binary hit rate at k (1.0 if at least one hit in top-k, else 0.0)."""
    if k <= 0:
        return 0.0
    return 1.0 if any(hits[:k]) else 0.0


def compute_ndcg_at_k(hits: Sequence[bool], total_relevant: int, k: int) -> float:
    """Compute nDCG@k with binary relevance.

    Args:
        hits: Sequence of bools for top-k results.
        total_relevant: Total number of relevant documents known to exist (minimum 1).
        k: Cutoff rank.
    """
    if k <= 0 or total_relevant <= 0:
        return 0.0

    k_hits = hits[:k]
    # DCG = sum(rel_i / log2(i + 1)) where i is 1-indexed
    dcg = sum((1.0 / math.log2(i + 1)) for i, hit in enumerate(k_hits, start=1) if hit)

    # IDCG = ideal DCG where min(k, total_relevant) relevant items are at top ranks
    ideal_hits = min(k, total_relevant)
    idcg = sum((1.0 / math.log2(i + 1)) for i in range(1, ideal_hits + 1))

    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def compute_all_clauses_covered_at_k(
    chunk_metas: Sequence[Dict[str, Any]], gold_entry: Dict[str, Any], k: int
) -> float:
    """For multi_clause questions, return 1.0 if all gold clauses are covered in top-k chunks, else 0.0."""
    gold_clauses = set(gold_entry.get("clauses", []))
    if not gold_clauses:
        return 1.0
    covered = get_relevant_clauses_covered(chunk_metas[:k], gold_entry)
    return 1.0 if gold_clauses.issubset(covered) else 0.0


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Calculate sample mean and 95% bootstrap confidence interval with a fixed seed.

    Returns:
        (mean, ci_lower, ci_upper)
    """
    arr = np.array(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    if len(arr) == 1:
        return mean, mean, mean

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    boot_means = np.mean(arr[indices], axis=1)

    alpha = (1.0 - ci) / 2.0
    ci_lower = float(np.percentile(boot_means, alpha * 100))
    ci_upper = float(np.percentile(boot_means, (1.0 - alpha) * 100))
    return mean, ci_lower, ci_upper


def evaluate_retrieval_run(
    per_question_results: Sequence[Dict[str, Any]],
    k_values: Sequence[int] = (1, 3, 5, 10),
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute overall and per-question_type metrics across evaluation questions.

    per_question_results is a sequence of dicts, each with:
    - id: question ID
    - question_type: str
    - hits: list[bool] (hits at rank 1..K)
    - total_relevant: int
    - all_clauses_covered_at_k: dict[int, float] (optional, for multi_clause)
    - latency_ms: float
    """
    if not per_question_results:
        return {}

    def aggregate_subset(subset: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {}

        results: Dict[str, Any] = {"n_questions": n}

        # Recall@k (HitRate@k)
        for k in k_values:
            recalls = [compute_recall_at_k(q["hits"], k) for q in subset]
            mean, lo, hi = bootstrap_ci(recalls, seed=seed)
            results[f"recall@{k}"] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}

        # MRR
        mrrs = [compute_reciprocal_rank(q["hits"]) for q in subset]
        mean, lo, hi = bootstrap_ci(mrrs, seed=seed)
        results["mrr"] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}

        # nDCG@k
        for k in k_values:
            ndcgs = [
                compute_ndcg_at_k(q["hits"], q.get("total_relevant", 1), k)
                for q in subset
            ]
            mean, lo, hi = bootstrap_ci(ndcgs, seed=seed)
            results[f"ndcg@{k}"] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}

        # For multi_clause questions: all_clauses_covered@k
        multi_clause_items = [q for q in subset if q.get("question_type") == "multi_clause"]
        if multi_clause_items:
            for k in k_values:
                covs = [
                    q.get("all_clauses_covered_at_k", {}).get(k, 0.0)
                    for q in multi_clause_items
                ]
                mean, lo, hi = bootstrap_ci(covs, seed=seed)
                results[f"all_clauses_covered@{k}"] = {
                    "mean": round(mean, 4),
                    "ci95": [round(lo, 4), round(hi, 4)],
                }

        # Latency p50 and p95
        latencies = [q["latency_ms"] for q in subset if "latency_ms" in q]
        if latencies:
            results["latency_p50_ms"] = round(float(np.percentile(latencies, 50)), 2)
            results["latency_p95_ms"] = round(float(np.percentile(latencies, 95)), 2)

        return results

    # Overall metrics
    overall_metrics = aggregate_subset(per_question_results)

    # Per question_type breakdown
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for q in per_question_results:
        qt = q.get("question_type", "unknown")
        by_type.setdefault(qt, []).append(q)

    type_metrics = {qt: aggregate_subset(q_list) for qt, q_list in by_type.items()}

    return {
        "overall": overall_metrics,
        "by_question_type": type_metrics,
    }

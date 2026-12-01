from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from regrag.config import get_config
from regrag.evaluation.relevance import is_chunk_relevant_to_question
from regrag.evaluation.retrieval_metrics import (
    compute_all_clauses_covered_at_k,
    evaluate_retrieval_run,
)
from regrag.retrieval.base import RetrievedChunk, Retriever
from regrag.retrieval.registry import get_retriever


def run_retrieval_benchmark(
    mode: str = "vector",
    split: str = "test",
    questions_file: Optional[str | Path] = None,
    unanswerable_file: str | Path = "data/eval/unanswerable.jsonl",
    k: int = 10,
    output_dir: str | Path = "results",
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute evaluation benchmark for a given retriever and split."""
    config = get_config()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    figures_dir = out_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Resolve questions file: prefer data/eval/questions.jsonl if present, else fallback
    if questions_file is None:
        if Path("data/eval/questions.jsonl").exists():
            questions_file = Path("data/eval/questions.jsonl")
        else:
            questions_file = Path("data/eval/questions_template.jsonl")
    q_path = Path(questions_file)

    if not q_path.exists():
        raise FileNotFoundError(f"Questions file not found: {q_path}")

    # Load questions (filter out template and EXAMPLE rows per A3)
    all_questions: List[Dict[str, Any]] = []
    with open(q_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                q_item = json.loads(line)
                q_id = str(q_item.get("id", ""))
                if q_id.startswith("template") or q_id.startswith("EXAMPLE"):
                    continue
                all_questions.append(q_item)

    if not all_questions:
        print(f"Notice: No real evaluation questions found in {q_path.name} (all rows are templates/examples).")
        return {}

    # Filter by split
    if split.lower() == "all":
        questions = all_questions
    else:
        questions = [q for q in all_questions if q.get("split", "test").lower() == split.lower()]

    if not questions:
        print(f"Warning: No questions found for split '{split}' in {q_path.name}.")
        return {}

    # Initialize retriever
    retriever = get_retriever(mode)

    # Load all chunk metadata from chunks.jsonl to compute exact total_relevant per question for nDCG
    all_chunk_metas: List[Dict[str, Any]] = []
    chunks_path = Path(config.paths.chunks_file)
    if chunks_path.exists():
        with open(chunks_path, "r", encoding="utf-8") as cf:
            for line in cf:
                if line.strip():
                    all_chunk_metas.append(json.loads(line))

    per_question_results: List[Dict[str, Any]] = []
    per_question_inspection: List[Dict[str, Any]] = []

    print(f"Running benchmark on {len(questions)} question(s) [mode={mode}, split={split}, k={k}]...")

    for q in questions:
        t0 = time.time()
        retrieved: List[RetrievedChunk] = retriever.retrieve(q["question"], k=k)
        lat_ms = round((time.time() - t0) * 1000, 2)

        hits: List[bool] = []
        chunk_details: List[Dict[str, Any]] = []

        for c in retrieved:
            is_hit = is_chunk_relevant_to_question(c.metadata, q)
            hits.append(is_hit)
            chunk_details.append({
                "chunk_id": c.chunk_id,
                "score": round(float(c.score), 4),
                "rank": c.rank,
                "hit": is_hit,
            })

        # Calculate all-gold-clauses covered for multi_clause questions
        all_clauses_cov = {}
        if q.get("question_type") == "multi_clause":
            gold_first = q.get("gold", [{}])[0]
            chunk_metas = [c.metadata for c in retrieved]
            for cutoff in (1, 3, 5, 10):
                all_clauses_cov[cutoff] = compute_all_clauses_covered_at_k(chunk_metas, gold_first, cutoff)

        total_rel = sum(1 for cm in all_chunk_metas if is_chunk_relevant_to_question(cm, q)) if all_chunk_metas else len(q.get("gold", [1]))
        per_question_results.append({
            "id": q["id"],
            "question_type": q.get("question_type", "unknown"),
            "hits": hits,
            "total_relevant": max(1, total_rel),
            "all_clauses_covered_at_k": all_clauses_cov,
            "latency_ms": lat_ms,
            "top_score": float(retrieved[0].score) if retrieved else 0.0,
        })

        per_question_inspection.append({
            "id": q["id"],
            "question": q["question"],
            "question_type": q.get("question_type", "unknown"),
            "split": q.get("split", split),
            "hits": hits,
            "top_chunks": chunk_details,
            "latency_ms": lat_ms,
        })

    # Compute metrics
    metrics = evaluate_retrieval_run(per_question_results, k_values=(1, 3, 5, 10), seed=seed)

    # 1. Write results/per_question_<mode>.jsonl
    inspection_file = out_path / f"per_question_{mode}.jsonl"
    with open(inspection_file, "w", encoding="utf-8") as f:
        for item in per_question_inspection:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote inspection details to {inspection_file}")

    # 2. Append row to results/benchmark_results.csv
    csv_file = out_path / "benchmark_results.csv"
    csv_exists = csv_file.exists()

    config_str = f"{config.chunking.size_tokens}_{config.chunking.overlap_tokens}_{config.embedding.model}"
    config_hash = hashlib.md5(config_str.encode()).hexdigest()[:8]
    timestamp = datetime.now(timezone.utc).isoformat()

    overall = metrics.get("overall", {})
    row = {
        "timestamp": timestamp,
        "mode": mode,
        "split": split,
        "config_hash": config_hash,
        "chunk_size": config.chunking.size_tokens,
        "chunk_overlap": config.chunking.overlap_tokens,
        "overlap_sentences": config.chunking.overlap_sentences,
        "exclude_annex": config.chunking.exclude_annex,
        "embedding_model": config.embedding.model,
        "n_questions": len(questions),
        "recall@1": overall.get("recall@1", {}).get("mean"),
        "recall@1_ci95": overall.get("recall@1", {}).get("ci95"),
        "recall@3": overall.get("recall@3", {}).get("mean"),
        "recall@3_ci95": overall.get("recall@3", {}).get("ci95"),
        "recall@5": overall.get("recall@5", {}).get("mean"),
        "recall@5_ci95": overall.get("recall@5", {}).get("ci95"),
        "recall@10": overall.get("recall@10", {}).get("mean"),
        "recall@10_ci95": overall.get("recall@10", {}).get("ci95"),
        "mrr": overall.get("mrr", {}).get("mean"),
        "mrr_ci95": overall.get("mrr", {}).get("ci95"),
        "ndcg@1": overall.get("ndcg@1", {}).get("mean"),
        "ndcg@1_ci95": overall.get("ndcg@1", {}).get("ci95"),
        "ndcg@3": overall.get("ndcg@3", {}).get("mean"),
        "ndcg@3_ci95": overall.get("ndcg@3", {}).get("ci95"),
        "ndcg@5": overall.get("ndcg@5", {}).get("mean"),
        "ndcg@5_ci95": overall.get("ndcg@5", {}).get("ci95"),
        "ndcg@10": overall.get("ndcg@10", {}).get("mean"),
        "ndcg@10_ci95": overall.get("ndcg@10", {}).get("ci95"),
        "all_clauses_covered@5": overall.get("all_clauses_covered@5", {}).get("mean", "N/A"),
        "all_clauses_covered@10": overall.get("all_clauses_covered@10", {}).get("mean", "N/A"),
        "latency_p50_ms": overall.get("latency_p50_ms"),
        "latency_p95_ms": overall.get("latency_p95_ms"),
    }

    fieldnames = list(row.keys())
    with open(csv_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not csv_exists:
            writer.writeheader()
        writer.writerow(row)
    print(f"Appended results row to {csv_file}")

    # 3. If split == 'val' or 'all': Run Abstention Analysis (B7)
    val_subset = [q for q in per_question_results if q.get("split") == "val" or split in ("val", "all")]
    if val_subset and Path(unanswerable_file).exists():
        run_abstention_analysis(
            val_results=val_subset,
            retriever=retriever,
            unanswerable_file=unanswerable_file,
            output_dir=out_path,
        )

    return metrics


def run_abstention_analysis(
    val_results: Sequence[Dict[str, Any]],
    retriever: Retriever,
    unanswerable_file: str | Path,
    output_dir: Path,
) -> Dict[str, Any]:
    """Perform Abstention analysis on VAL split vs Unanswerable questions (B7)."""
    # Exclude templates and examples from val_results
    real_val_results = [
        q for q in val_results
        if not str(q.get("id", "")).startswith(("template", "EXAMPLE"))
    ]

    if len(real_val_results) < 10:
        print(
            f"\n[ABSTENTION ANALYSIS REFUSED]: Validation set has only {len(real_val_results)} "
            f"real answerable question(s). Abstention analysis requires at least 10 real answerable questions to run."
        )
        return {}

    print("\n--- Running Abstention Analysis on VAL Split (B7) ---")

    # Load unanswerable questions
    unans_items: List[Dict[str, Any]] = []
    with open(unanswerable_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                unans_items.append(json.loads(line))

    # Retrieve top scores for unanswerable questions
    for u in unans_items:
        ret = retriever.retrieve(u["question"], k=1)
        u["top_score"] = float(ret[0].score) if ret else 0.0

    ans_scores = [q["top_score"] for q in val_results]
    unans_scores = [u["top_score"] for u in unans_items]

    nd_scores = [u["top_score"] for u in unans_items if u.get("kind") == "near_domain"]
    ood_scores = [u["top_score"] for u in unans_items if u.get("kind") == "out_of_domain"]

    # Compute ROC AUCs if both positive and negative samples exist
    auc_overall = None
    auc_nd = None
    auc_ood = None

    if ans_scores and unans_scores:
        y_true = [1] * len(ans_scores) + [0] * len(unans_scores)
        y_scores = ans_scores + unans_scores
        try:
            auc_overall = round(float(roc_auc_score(y_true, y_scores)), 4)
        except Exception:
            pass

    if ans_scores and nd_scores:
        y_true_nd = [1] * len(ans_scores) + [0] * len(nd_scores)
        y_scores_nd = ans_scores + nd_scores
        try:
            auc_nd = round(float(roc_auc_score(y_true_nd, y_scores_nd)), 4)
        except Exception:
            pass

    if ans_scores and ood_scores:
        y_true_ood = [1] * len(ans_scores) + [0] * len(ood_scores)
        y_scores_ood = ans_scores + ood_scores
        try:
            auc_ood = round(float(roc_auc_score(y_true_ood, y_scores_ood)), 4)
        except Exception:
            pass

    # Threshold sweep from 0.30 to 0.90 in increments of 0.02
    thresholds = [round(t, 2) for t in np.arange(0.30, 0.92, 0.02)]
    sweep_rows: List[Dict[str, Any]] = []

    for t in thresholds:
        # False-abstention rate on answerable: fraction where score < t
        false_abstention = sum(1 for s in ans_scores if s < t) / max(1, len(ans_scores))
        # Correct-abstention rate on unanswerable: fraction where score < t
        correct_abstention_all = sum(1 for s in unans_scores if s < t) / max(1, len(unans_scores))
        correct_abstention_nd = sum(1 for s in nd_scores if s < t) / max(1, len(nd_scores)) if nd_scores else 0.0
        correct_abstention_ood = sum(1 for s in ood_scores if s < t) / max(1, len(ood_scores)) if ood_scores else 0.0

        sweep_rows.append({
            "threshold": t,
            "false_abstention_rate_answerable": round(false_abstention, 4),
            "correct_abstention_rate_overall": round(correct_abstention_all, 4),
            "correct_abstention_rate_near_domain": round(correct_abstention_nd, 4),
            "correct_abstention_rate_out_of_domain": round(correct_abstention_ood, 4),
        })

    # Write sweep CSV
    sweep_file = output_dir / "abstention_threshold_sweep.csv"
    with open(sweep_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)
    print(f"Wrote threshold sweep to {sweep_file}")

    # Plot Tradeoff and save to results/figures/abstention_tradeoff.png
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 5))
        thresh_vals = [r["threshold"] for r in sweep_rows]
        fa_vals = [r["false_abstention_rate_answerable"] for r in sweep_rows]
        ca_all = [r["correct_abstention_rate_overall"] for r in sweep_rows]
        ca_nd = [r["correct_abstention_rate_near_domain"] for r in sweep_rows]
        ca_ood = [r["correct_abstention_rate_out_of_domain"] for r in sweep_rows]

        plt.plot(thresh_vals, fa_vals, label="False-Abstention (Answerable)", color="red", linestyle="--")
        plt.plot(thresh_vals, ca_all, label="Correct-Abstention (All Unanswerable)", color="blue", linewidth=2)
        if nd_scores:
            plt.plot(thresh_vals, ca_nd, label="Correct-Abstention (Near-Domain)", color="orange")
        if ood_scores:
            plt.plot(thresh_vals, ca_ood, label="Correct-Abstention (Out-of-Domain)", color="green")

        plt.axvline(x=0.55, color="gray", linestyle=":", label="Provisional Threshold (0.55)")
        plt.xlabel("Confidence / Similarity Threshold")
        plt.ylabel("Rate")
        plt.title("Abstention Trade-off Curve on Validation Split")
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plot_path = output_dir / "figures" / "abstention_tradeoff.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Saved abstention plot to {plot_path}")
    except Exception as e:
        print(f"Note: Plot generation failed ({e})")

    print(f"Abstention ROC AUC Summary (VAL):")
    print(f"  - Overall ROC AUC: {auc_overall}")
    print(f"  - Near-domain ROC AUC: {auc_nd}")
    print(f"  - Out-of-domain ROC AUC: {auc_ood}")
    print("NOTE: Config thresholds have NOT been modified per instructions.")

    return {
        "auc_overall": auc_overall,
        "auc_near_domain": auc_nd,
        "auc_out_of_domain": auc_ood,
    }

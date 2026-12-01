import json
from collections import defaultdict
import numpy as np
from regrag.evaluation.retrieval_metrics import (
    compute_recall_at_k,
    compute_reciprocal_rank,
    evaluate_retrieval_run,
)

def load_mode(mode):
    data = {}
    with open(f"results/per_question_{mode}.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                data[item["id"]] = item
    return data

modes_data = {m: load_mode(m) for m in ["vector", "bm25", "hybrid", "hybrid_rerank"]}
qids = sorted(modes_data["vector"].keys())

pairs = [
    ("hybrid_rerank", "vector"),
    ("hybrid_rerank", "bm25"),
    ("bm25", "vector"),
    ("hybrid", "bm25"),
]

rng = np.random.default_rng(42)
n_resamples = 10000

print("=== PAIRED BOOTSTRAP (10,000 resamples, seed=42) ON TEST SPLIT ===")
for m_a, m_b in pairs:
    print(f"\nPair: {m_a} vs {m_b}")
    for metric_name, fn in [
        ("Recall@1", lambda h: compute_recall_at_k(h, 1)),
        ("Recall@3", lambda h: compute_recall_at_k(h, 3)),
        ("MRR", lambda h: compute_reciprocal_rank(h)),
    ]:
        diffs = np.array([
            fn(modes_data[m_a][qid]["hits"]) - fn(modes_data[m_b][qid]["hits"])
            for qid in qids
        ], dtype=float)
        n_differ = int(np.sum(diffs != 0.0))
        mean_diff = float(np.mean(diffs))
        idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
        boot_means = np.mean(diffs[idx], axis=1)
        lo = float(np.percentile(boot_means, 2.5))
        hi = float(np.percentile(boot_means, 97.5))
        print(f"  {metric_name:<10}: mean_diff={mean_diff:+.4f}, 95% CI=[{lo:+.4f}, {hi:+.4f}], n_differ={n_differ}/{len(qids)}")

print("\n=== PER-QUESTION-TYPE COUNTS (TEST SPLIT) ===")
counts = defaultdict(int)
for qid in qids:
    counts[modes_data["vector"][qid]["question_type"]] += 1
for qt, c in sorted(counts.items()):
    flag = " [n < 5]" if c < 5 else ""
    print(f"  {qt:<15}: n={c}{flag}")

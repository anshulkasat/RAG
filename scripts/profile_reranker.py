import json
import time
import numpy as np
from regrag.config import get_config
from regrag.indexing.bm25_store import tokenize_regulatory_text
from regrag.retrieval.vector import VectorRetriever
from regrag.retrieval.bm25 import BM25Retriever
from regrag.retrieval.hybrid import HybridRetriever
from regrag.retrieval.reranker import RerankRetriever
from regrag.evaluation.relevance import is_chunk_relevant_to_question
from regrag.evaluation.retrieval_metrics import compute_recall_at_k, compute_reciprocal_rank

config = get_config()
query = "What are the primary governance responsibilities assigned to the Board regarding liquidity risk?"

vec_ret = VectorRetriever()
bm25_ret = BM25Retriever()
hyb_ret = HybridRetriever(vector_retriever=vec_ret, bm25_retriever=bm25_ret, candidate_pool=30)
rerank_ret = RerankRetriever(candidate_retriever=hyb_ret)

# 1. Profile single query
t0 = time.time()
q_emb = vec_ret.vector_store.embedder.embed_query(query)
t_embed = (time.time() - t0) * 1000

t0 = time.time()
q_tok = tokenize_regulatory_text(query)
t_tok = (time.time() - t0) * 1000

t0 = time.time()
candidates = hyb_ret.retrieve(query, k=30)
t_hyb = (time.time() - t0) * 1000

pairs = [(query, c.text) for c in candidates]
max_len = rerank_ret.cross_encoder.max_length
tokenizer = rerank_ret.cross_encoder.tokenizer
exceed_count = sum(1 for q_t, c_t in pairs if len(tokenizer.encode(q_t, c_t)) > max_len)

t0 = time.time()
_ = rerank_ret.cross_encoder.predict(pairs, batch_size=32, show_progress_bar=False)
t_ce = (time.time() - t0) * 1000

print("=== SINGLE QUERY PROFILE (candidate_pool=30) ===")
print(f"  Embedding query:       {t_embed:.2f} ms")
print(f"  BM25 tokenization:     {t_tok:.2f} ms")
print(f"  Hybrid retrieval+RRF:  {t_hyb:.2f} ms")
print(f"  Cross-encoder (30):    {t_ce:.2f} ms")
print(f"  Reranker max_length:   {max_len}")
print(f"  Candidates > max_len:  {exceed_count}/30")

# 2. VAL split sweep over candidate_pool = 10, 15, 20, 30
val_qs = [json.loads(l) for l in open("data/eval/questions.jsonl", encoding="utf-8") if l.strip()]
val_qs = [q for q in val_qs if q.get("split") == "val"]

print(f"\n=== CANDIDATE_POOL SWEEP ON VAL SPLIT (n={len(val_qs)}) ===")
for pool in [10, 15, 20, 30]:
    hyb_ret.candidate_pool = pool
    rerank_ret.candidate_pool = pool
    r1s, mrrs, lats = [], [], []
    for q in val_qs:
        t0 = time.time()
        chunks = rerank_ret.retrieve(q["question"], k=10)
        lats.append((time.time() - t0) * 1000)
        hits = [is_chunk_relevant_to_question(c.metadata, q) for c in chunks]
        r1s.append(compute_recall_at_k(hits, 1))
        mrrs.append(compute_reciprocal_rank(hits))
    print(f"  pool={pool:<2}: Recall@1={np.mean(r1s):.4f}, MRR={np.mean(mrrs):.4f}, p50_lat={np.percentile(lats, 50):.2f}ms, mean_lat={np.mean(lats):.2f}ms")

# RegRAG: Benchmarking Retrieval Strategies for Domain-Specific Question Answering

A Retrieval-Augmented Generation (RAG) system over real regulatory documents (default domain: **RBI Master Directions and Circulars**), built to **systematically compare four retrieval strategies** (vector, BM25, hybrid, and hybrid + cross-encoder reranking) and quantify their impact on retrieval quality and answer faithfulness.

> **Core idea:** In production RAG systems, bad answers are usually caused by bad retrieval, not a bad LLM. This project treats retrieval as the thing to be engineered and measured, rather than wiring components together and hoping for the best.

---

## Table of Contents

1. [Project Goals](#1-project-goals)
2. [What Makes This Different](#2-what-makes-this-different)
3. [System Architecture](#3-system-architecture)
4. [Retrieval Strategies Compared](#4-retrieval-strategies-compared)
5. [Tech Stack](#5-tech-stack)
6. [Repository Structure](#6-repository-structure)
7. [Detailed Component Specifications](#7-detailed-component-specifications)
8. [Evaluation Methodology](#8-evaluation-methodology)
9. [Experiments and Ablations](#9-experiments-and-ablations)
10. [Results](#10-results)
11. [Setup and Usage](#11-setup-and-usage)
12. [Deployment](#12-deployment)
13. [Build Plan and Milestones](#13-build-plan-and-milestones)
14. [Acceptance Criteria](#14-acceptance-criteria)
15. [Limitations and Future Work](#15-limitations-and-future-work)
16. [Instructions for AI Coding Agents](#16-instructions-for-ai-coding-agents)

---

## 1. Project Goals

| # | Goal | Description |
|---|------|-------------|
| 1 | **Build a complete RAG pipeline** | Ingestion, chunking, embedding, indexing, retrieval, reranking, grounded generation, citations |
| 2 | **Benchmark retrieval strategies** | Compare vector-only, BM25-only, hybrid (RRF), and hybrid + reranker on the same corpus and question set |
| 3 | **Measure, don't guess** | Evaluate with Recall@k, MRR, nDCG@k (retrieval) and Faithfulness / Answer Relevancy (generation) |
| 4 | **Handle failure gracefully** | Refuse to answer ("I don't know") when retrieved evidence is insufficient |
| 5 | **Ship a usable demo** | Deployed web UI and REST API with source citations |

**Non-goals:** training or fine-tuning an LLM, building an autonomous agent, or providing legal/financial advice. This is a retrieval-engineering and evaluation project.

---

## 2. What Makes This Different

Most RAG demos are "chat with a PDF" wrappers around a framework. This project differs in four ways:

- **Real, messy data:** Long regulatory PDFs with tables, nested clauses, and precise terminology (for example, "Master Direction on Digital Lending", "NPA classification norms").
- **Controlled comparison:** Every retrieval strategy runs against the same chunks, the same questions, and the same generator, so differences are attributable to retrieval alone.
- **Quantified results:** A hand-built gold evaluation set with ground-truth source passages for every question.
- **Failure-aware design:** Confidence thresholds and abstention behavior are tested explicitly with unanswerable questions.

---

## 3. System Architecture

### 3.1 Indexing Pipeline (offline, run once per corpus)

```
PDFs ──► Parse & Clean ──► Chunk (with metadata) ──► Embed ──► Vector Index (Chroma)
                                   │
                                   └──────────────► Tokenize ──► BM25 Index
```

1. **Load:** Read PDFs from `data/raw/`.
2. **Parse and clean:** Extract text page by page, strip headers/footers/page numbers, normalize whitespace and hyphenation.
3. **Chunk:** Split into overlapping chunks, preferring structural boundaries (section/clause headings), falling back to token-count splits.
4. **Attach metadata:** Document title, source URL, page number, section heading, chunk ID.
5. **Embed:** Encode each chunk with a sentence-embedding model.
6. **Index:** Store vectors + metadata in Chroma; build a separate BM25 index over the same chunks.

### 3.2 Query Pipeline (online, per question)

```
Question
   │
   ├──► Vector Retriever ──┐
   │                       ├──► Fusion (RRF) ──► Top-N candidates ──► Cross-Encoder Reranker ──► Top-k
   └──► BM25 Retriever ────┘                                                                      │
                                                                                                  ▼
                                                    Confidence Check ──(low)──► "Insufficient information"
                                                                │
                                                              (ok)
                                                                ▼
                                                  Prompt Builder ──► LLM ──► Answer + Citations
```

The retrieval stage is **swappable**: a single config value selects `vector`, `bm25`, `hybrid`, or `hybrid_rerank`, which is what makes benchmarking clean.

---

## 4. Retrieval Strategies Compared

| Strategy | Mechanism | Strengths | Weaknesses |
|----------|-----------|-----------|------------|
| **Vector-only** | Cosine similarity between query and chunk embeddings | Captures semantics and paraphrases ("tax saving" ≈ "deduction") | May miss exact identifiers, section numbers, rare terms |
| **BM25-only** | Lexical term-frequency / inverse-document-frequency scoring | Excellent for exact terms, numbers, codes, acronyms | No understanding of synonyms or paraphrase |
| **Hybrid (RRF)** | Reciprocal Rank Fusion of vector and BM25 ranked lists | Combines semantic and lexical signals; robust across query types | More components; fusion constant needs tuning |
| **Hybrid + Reranker** | Retrieve top-N (e.g., 20-50) via hybrid, then rescore each (query, chunk) pair with a cross-encoder and keep top-k | Highest precision; reads query and passage jointly | Adds latency; cost scales with N |

**Reciprocal Rank Fusion:** `score(d) = Σ 1 / (k + rank_i(d))` across retrievers, with `k = 60` by default (configurable).

---

## 5. Tech Stack

| Layer | Tooling |
|-------|---------|
| Language | Python 3.10+ |
| PDF parsing | PyMuPDF (`fitz`), `pdfplumber` for tables |
| Chunking | Custom structure-aware splitter; `tiktoken` for token counting |
| Embeddings | `sentence-transformers` (default: `BAAI/bge-small-en-v1.5`; ablate with `bge-base`, `all-MiniLM-L6-v2`) |
| Vector store | ChromaDB (persistent local) |
| Lexical search | `rank_bm25` |
| Reranker | `BAAI/bge-reranker-base` via `sentence-transformers` CrossEncoder |
| LLM | Provider-agnostic interface (hosted API or local model via Ollama) |
| Evaluation | Custom metrics (Recall@k, MRR, nDCG@k) + RAGAS (faithfulness, answer relevancy) |
| API | FastAPI |
| UI | Streamlit (or Gradio) |
| Config | YAML + Pydantic settings |
| Testing | pytest |
| Packaging | `requirements.txt` / `pyproject.toml`, optional Docker |

---

## 6. Repository Structure

```
regrag/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .env.example
├── Dockerfile
├── configs/
│   ├── default.yaml              # chunk size, overlap, models, k, thresholds
│   └── experiments/              # one YAML per ablation run
├── data/
│   ├── raw/                      # source PDFs (not committed if large; see data/README.md)
│   ├── processed/                # cleaned text + chunks (jsonl)
│   └── eval/
│       ├── questions.jsonl       # gold evaluation set
│       └── unanswerable.jsonl    # out-of-scope questions for abstention tests
├── src/regrag/
│   ├── config.py                 # Pydantic settings loader
│   ├── ingestion/
│   │   ├── loader.py             # PDF loading
│   │   ├── cleaner.py            # header/footer removal, normalization
│   │   └── chunker.py            # structure-aware chunking + metadata
│   ├── indexing/
│   │   ├── embedder.py           # embedding model wrapper
│   │   ├── vector_store.py       # Chroma build/load
│   │   └── bm25_store.py         # BM25 build/load (pickled)
│   ├── retrieval/
│   │   ├── base.py               # Retriever interface
│   │   ├── vector.py
│   │   ├── bm25.py
│   │   ├── hybrid.py             # RRF fusion
│   │   └── reranker.py           # cross-encoder reranking
│   ├── generation/
│   │   ├── llm.py                # provider-agnostic LLM client
│   │   ├── prompts.py            # grounded-answer prompt templates
│   │   └── pipeline.py           # end-to-end RAG orchestration + abstention
│   ├── evaluation/
│   │   ├── retrieval_metrics.py  # Recall@k, MRR, nDCG@k
│   │   ├── generation_metrics.py # RAGAS wrappers
│   │   └── run_benchmark.py      # runs all strategies, writes results
│   └── api/
│       └── main.py               # FastAPI app
├── app/
│   └── streamlit_app.py          # demo UI
├── scripts/
│   ├── build_index.py
│   ├── run_benchmark.py
│   └── run_ablations.py
├── results/
│   ├── benchmark_results.csv
│   ├── ablations.csv
│   └── figures/                  # plots used in this README
├── notebooks/
│   └── error_analysis.ipynb      # failure-case inspection
└── tests/
    ├── test_chunker.py
    ├── test_retrievers.py
    ├── test_metrics.py
    └── test_pipeline.py
```

---

## 7. Detailed Component Specifications

### 7.1 Corpus
- **Default domain:** RBI Master Directions and Circulars (publicly available PDFs from rbi.org.in).
- **Target size:** 1,000+ pages across 20-40 documents.
- **Swappable:** The pipeline is domain-agnostic. Replacing `data/raw/` with SEBI regulations, Income Tax / GST notifications, or university regulations should require **no code changes**, only a new evaluation set.
- Maintain `data/README.md` listing every document, its source URL, and its download date.

### 7.2 Chunking
- Default: **512 tokens, 64-token overlap** (configurable).
- Prefer splitting on structural boundaries (numbered clauses, headings) before falling back to token windows.
- Each chunk must carry: `chunk_id`, `doc_id`, `doc_title`, `page_start`, `page_end`, `section_heading`, `text`, `token_count`.
- **Page numbering standard**: `page_start` and `page_end` strictly record the **physical (1-based) PDF page index** (as reported by PyMuPDF `page.number + 1`), *not* document-printed folio numbers, guaranteeing unambiguous mapping across PDF viewers and evaluation sets.
- Persist chunks as `data/processed/chunks.jsonl` so all retrievers index **identical** chunks.

### 7.3 Retrievers
All retrievers implement one interface:

```python
class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]: ...
```

where `RetrievedChunk` contains `chunk_id`, `text`, `metadata`, `score`, and `rank`.

- **VectorRetriever:** embeds the query (with the model's recommended query instruction prefix if applicable) and queries Chroma.
- **BM25Retriever:** lowercases, tokenizes, removes stopwords (domain-aware), scores with BM25Okapi.
- **HybridRetriever:** fetches top-N from each, fuses with RRF, returns top-k.
- **Reranker:** takes the top-N candidates from the hybrid retriever, scores each `(query, chunk)` pair with the cross-encoder, and returns the top-k by reranker score.

### 7.4 Generation
- Prompt must instruct the model to: (1) answer **only** from the provided context, (2) cite sources as `[doc_title, p.X]`, (3) say it does not have enough information if the context does not contain the answer.
- Retrieved chunks are numbered in the prompt so the model can cite them.
- Temperature set low (0.0-0.2) for reproducibility.

### 7.5 Abstention / Confidence Gate
- If the top reranker score (or top vector similarity, for non-reranked modes) falls below a tunable threshold, skip generation and return a standardized "insufficient information" response.
- Threshold is tuned on a validation split using the answerable + unanswerable question sets, optimizing the trade-off between answering correctly and wrongly answering out-of-scope questions.

### 7.6 Response Schema (API)

```json
{
  "answer": "string",
  "citations": [
    {"doc_title": "string", "page": 12, "chunk_id": "string", "snippet": "string"}
  ],
  "retrieval_mode": "hybrid_rerank",
  "abstained": false,
  "latency_ms": {"retrieval": 0, "rerank": 0, "generation": 0}
}
```

---

## 8. Evaluation Methodology

### 8.1 Gold Evaluation Set
- **Size:** 75-100 answerable questions + 15-25 unanswerable (out-of-scope) questions.
- **Format (`data/eval/questions.jsonl`):**

```json
{
  "id": "q_001",
  "question": "What is the definition of Unencumbered assets under ALM directions?",
  "question_type": "exact_term | paraphrase | numeric | definitional | multi_clause | annex_table",
  "difficulty": "easy | medium | hard",
  "reference_answer": "…",
  "gold": [
    {
      "doc_id": "test_file",
      "clauses": [4],
      "pages": [8],
      "annex": false
    }
  ],
  "split": "val | test"
}
```

- **Relevance Hit Rule (`src/regrag/evaluation/relevance.py`):**
  A retrieved chunk is relevant to a question if:
  1. **Document ID Match:** `chunk.doc_id == gold.doc_id`.
  2. **Body Chunks (`chunk_type == "body"` without `gold.annex`):** The chunk's clause span `[clause_start, clause_end]` contains any gold clause (`any(clause_start <= cl <= clause_end for cl in gold.clauses)`).
  3. **Annex Chunks or Annex Gold (`chunk_type == "annex"` or `gold.annex == True`):** The chunk's physical page range `[page_start, page_end]` overlaps any gold page (`any(page_start <= p <= page_end for p in gold.pages)`).
  Gold labels use clause numbers and physical 1-based page numbers (never chunk IDs), ensuring ground truth persists across chunking ablations and re-indexing.

- **Question mix:** include paraphrased queries (favor vector), exact-term/number queries (favor BM25), and multi-chunk questions, so each retrieval strategy has cases where it should win.
- Write questions **manually from the documents** to avoid circularity; if LLM-assisted generation is used, every item must be human-verified.

### 8.2 Retrieval Metrics
| Metric | Meaning |
|--------|---------|
| **Recall@k** (k = 1, 3, 5, 10) | Fraction of questions where at least one gold chunk appears in the top-k |
| **MRR** | Mean of `1 / rank` of the first relevant chunk |
| **nDCG@k** | Rank-aware relevance score (useful for multi-chunk gold sets) |
| **Latency** | Median and p95 retrieval time per query |

### 8.3 Generation Metrics (RAGAS)
| Metric | Meaning |
|--------|---------|
| **Faithfulness** | Are all claims in the answer supported by retrieved context? |
| **Answer relevancy** | Does the answer address the question asked? |
| **Context precision / recall** | Quality of the retrieved context relative to the reference |
| **Citation accuracy** | Custom: fraction of cited sources that actually support the claim |

### 8.4 Abstention Metrics
- **Correct-abstention rate** on unanswerable questions
- **False-abstention rate** on answerable questions
- Reported at the chosen confidence threshold, plus a threshold-sweep curve

---

## 9. Experiments and Ablations

All experiments reuse the same evaluation set and generator.

| Experiment | Variable | Values |
|------------|----------|--------|
| E1 | Retrieval strategy | vector, BM25, hybrid, hybrid + rerank |
| E2 | Chunk size | 256, 512, 1024 tokens |
| E3 | Chunk overlap | 0, 64, 128 tokens |
| E4 | Embedding model | MiniLM, bge-small, bge-base |
| E5 | Top-k passed to LLM | 3, 5, 8 |
| E6 | Rerank candidate pool (N) | 10, 20, 50 |
| E7 | RRF constant | 20, 60, 100 |
| E8 | Query type breakdown | Metrics split by `question_type` |

Each run writes a row to `results/ablations.csv` with its full config, so every number is reproducible.

**Error analysis:** For each strategy, inspect the questions it fails on and categorize the cause (chunk boundary split the answer, vocabulary mismatch, table parsing error, ambiguous question, etc.). Summarize in `notebooks/error_analysis.ipynb` and in the Results section below.

---

## 10. Results

> **Status:** Fill this section from `results/benchmark_results.csv` once experiments are complete. Do not publish placeholder numbers.

### 10.1 Retrieval Benchmark (E1)

| Strategy | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency |
|----------|----------|----------|-----------|-----|---------|-------------|
| Vector-only | TBD | TBD | TBD | TBD | TBD | TBD |
| BM25-only | TBD | TBD | TBD | TBD | TBD | TBD |
| Hybrid (RRF) | TBD | TBD | TBD | TBD | TBD | TBD |
| Hybrid + Reranker | TBD | TBD | TBD | TBD | TBD | TBD |

### 10.2 End-to-End Generation Quality

| Strategy | Faithfulness | Answer Relevancy | Citation Accuracy | Correct Abstention |
|----------|--------------|------------------|-------------------|--------------------|
| Vector-only | TBD | TBD | TBD | TBD |
| Hybrid + Reranker | TBD | TBD | TBD | TBD |

### 10.3 Key Findings
*(To be written from real results. Suggested structure:)*
1. Which strategy performed best overall, and by how much over the vector-only baseline.
2. Which question types favored BM25 vs. vector search.
3. Optimal chunk size and why.
4. The latency cost of reranking vs. the precision gain.
5. Dominant failure modes found in error analysis.

---

## 11. Setup and Usage

### 11.1 Installation

```bash
git clone https://github.com/<your-username>/regrag.git
cd regrag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add LLM API key if using a hosted provider
```

### 11.2 Build the Index

```bash
# place PDFs in data/raw/, then:
python scripts/build_index.py --config configs/default.yaml
```

### 11.3 Ask a Question (CLI)

The canonical CLI entry point is `scripts/run_cli.py` (or `python -m regrag.generation.pipeline` when `regrag` is installed in editable mode via `pip install -e .`):

```bash
# Canonical script invocation
python scripts/run_cli.py \
  --mode vector \
  --question "What are the primary responsibilities assigned to the Board regarding liquidity risk?"

# Or via the installed module entry point:
python -m regrag.generation.pipeline \
  --mode vector \
  --question "What are the primary responsibilities assigned to the Board regarding liquidity risk?"
```

### 11.4 Run the Benchmark

```bash
python scripts/run_benchmark.py --config configs/default.yaml
python scripts/run_ablations.py --experiments configs/experiments/
```

### 11.5 Launch the API and UI

```bash
uvicorn regrag.api.main:app --reload          # http://localhost:8000/docs
streamlit run app/streamlit_app.py            # http://localhost:8501
```

### 11.6 Configuration (excerpt of `configs/default.yaml`)

```yaml
chunking:
  size_tokens: 512
  overlap_tokens: 64
embedding:
  model: BAAI/bge-small-en-v1.5
retrieval:
  mode: hybrid_rerank        # vector | bm25 | hybrid | hybrid_rerank
  top_k: 5
  candidate_pool: 30
  rrf_k: 60
reranker:
  model: BAAI/bge-reranker-base
generation:
  provider: anthropic        # or openai | ollama
  temperature: 0.1
abstention:
  enabled: true
  min_score: 0.0             # tuned on validation set
```

---

## 12. Deployment

- **Container:** `Dockerfile` builds the API + prebuilt index.
- **Hosting options:** Hugging Face Spaces (Streamlit/Gradio), Render, or Railway.
- **Requirements for the live demo:**
  - Retrieval-mode dropdown so visitors can compare strategies side by side
  - Citations displayed with source snippets and page numbers
  - Visible "insufficient information" behavior on out-of-scope questions
  - A short disclaimer that outputs are not legal or financial advice
- Add the live link and a short demo GIF at the top of this README.

---

## 13. Build Plan and Milestones

| Week | Milestone | Deliverables |
|------|-----------|--------------|
| **1** | Data and baseline | Corpus collected, parsing and cleaning done, chunks generated, vector index built, basic grounded Q&A with citations |
| **2** | Evaluation harness | 75-100 gold questions + unanswerable set, retrieval metrics script (Recall@k, MRR, nDCG), baseline numbers for vector-only |
| **3** | Full retrieval stack | BM25, RRF hybrid, cross-encoder reranker, unified benchmark runner, E1 results |
| **4** | Ablations and shipping | E2-E8 ablations, abstention tuning, RAGAS evaluation, API + UI, deployment, results and error analysis written into README |

---

## 14. Acceptance Criteria

The project is complete when all of the following hold:

- [ ] Index builds end-to-end from raw PDFs with one command
- [ ] All four retrieval modes selectable via config and exposed in CLI, API, and UI
- [ ] Every answer includes citations resolving to document title and page
- [ ] Gold evaluation set contains at least 75 answerable and 15 unanswerable questions
- [ ] Benchmark script reproduces the results table from a clean checkout
- [ ] At least five ablation experiments completed and recorded
- [ ] Abstention behavior implemented, tuned, and evaluated
- [ ] Unit tests pass for chunker, retrievers, and metrics
- [ ] README results section filled with real numbers and error analysis
- [ ] Live demo deployed and linked

---

## 15. Limitations and Future Work

**Known limitations**
- Tables and multi-column PDF layouts can degrade parsing quality.
- Evaluation set is small and hand-built, so confidence intervals are wide.
- Regulations get amended; the corpus is a snapshot and must be re-indexed for currency.
- Not a substitute for professional legal or compliance advice.

**Future work**
- Query rewriting and multi-step retrieval (agentic RAG)
- Metadata filtering (by issuing date, document type, applicability)
- Table-aware and multimodal retrieval
- Fine-tuning the embedding model on domain pairs
- GraphRAG for cross-document, multi-hop questions
- Automated freshness checks and incremental re-indexing

---

## 16. Instructions for AI Coding Agents

If you are an AI coding agent building this project from this README, follow these rules:

1. **Scaffold first.** Create the repository structure in Section 6 exactly, with stub modules and docstrings, before implementing logic.
2. **Respect the interface.** All retrievers must implement the `Retriever` protocol in Section 7.3 so they are interchangeable by config.
3. **One source of chunks.** Chunks are generated once and persisted to `data/processed/chunks.jsonl`. Vector and BM25 indexes must be built from this file so comparisons are fair.
4. **Config-driven.** No hard-coded model names, chunk sizes, or thresholds in code. Everything comes from `configs/default.yaml`.
5. **Reproducibility.** Set random seeds, pin dependency versions, keep generation temperature low, and log every experiment's full config with its results.
6. **Do not fabricate results.** Leave `TBD` in the Results section until numbers are produced by the benchmark scripts. Never invent metrics, evaluation questions, or document contents.
7. **Evaluation integrity.** Do not tune hyperparameters on the same questions used for the final reported numbers. Split the evaluation set into validation (for tuning thresholds) and test (for reporting).
8. **Grounded generation.** The generation prompt must restrict answers to the retrieved context, require citations, and instruct the model to abstain when the context is insufficient.
9. **Write tests alongside code** for chunking boundaries, RRF fusion correctness, metric calculations, and abstention logic.
10. **Build in milestone order** (Section 13). After each milestone, run its tests and confirm its acceptance criteria before moving on.
11. **Keep it simple first.** Implement without heavy frameworks (no LangChain/LlamaIndex dependency required) so each pipeline stage is explicit and inspectable.
12. **Ask before assuming.** If the domain, LLM provider, or hosting target is unspecified, use the defaults in this README and state the assumption clearly.

---

## License

MIT (or your preferred license).

## Acknowledgments

Built with `sentence-transformers`, ChromaDB, `rank_bm25`, RAGAS, FastAPI, and Streamlit. Source documents are publicly available from the Reserve Bank of India.

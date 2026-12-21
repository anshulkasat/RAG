"""Streamlit web application for RegRAG: upload any PDF, index it on the fly, and ask grounded questions."""

from __future__ import annotations

import hashlib
import html
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

import pymupdf
import streamlit as st

# Ensure src/ is importable when launched via `streamlit run app/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from regrag.config import get_config
from regrag.generation.llm import get_llm_client
from regrag.generation.pipeline import RAGPipeline, format_answer_with_sources
from regrag.generation.prompts import format_context_passage
from regrag.indexing.bm25_store import BM25Index
from regrag.indexing.embedder import Embedder
from regrag.indexing.vector_store import VectorStore
from regrag.ingestion.chunker import Chunk, count_tokens, write_chunks_to_jsonl
from regrag.ingestion.cleaner import remove_repeated_headers_footers
from regrag.ingestion.loader import load_pdf
from regrag.retrieval.base import RetrievedChunk
from regrag.retrieval.bm25 import BM25Retriever
from regrag.retrieval.hybrid import HybridRetriever
from regrag.retrieval.reranker import RerankRetriever
from regrag.retrieval.vector import VectorRetriever


st.set_page_config(
    page_title="RAGing",
    page_icon="◎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,600;1,6..72,400&family=Inter:wght@400;500;600&display=swap');

:root {
  --bg: #1c1c1c;
  --surface: #232323;
  --surface-2: #2a2a2a;
  --border: #363636;
  --text: #ececec;
  --muted: #9a9a9a;
  --accent: #3b82f6;
  --accent-bg: #1e3a5f;
  --green: #4ade80;
  --green-bg: #163322;
  --amber-bg: #2e2612;
  --amber-border: #66521b;
}

.stApp {
  background-color: var(--bg);
  color: var(--text);
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  overflow: hidden !important;
  height: 100vh !important;
}
[data-testid="stAppViewContainer"] {
  overflow: hidden !important;
  height: 100vh !important;
}

/* Hide default Streamlit chrome */
#MainMenu, footer, header[data-testid="stHeader"] {
  visibility: hidden;
  height: 0;
}
.block-container {
  box-sizing: border-box !important;
  padding: 12px 24px 16px 24px !important;
  max-width: 100% !important;
  width: 100% !important;
  height: 100vh !important;
  overflow: hidden !important;
  display: flex !important;
  flex-direction: column !important;
}
.block-container > div[data-testid="stVerticalBlock"] {
  display: flex !important;
  flex-direction: column !important;
  flex: 1 1 auto !important;
  min-height: 0 !important;
  height: 100% !important;
}

/* Equal-height split-view cards filling remaining viewport */
div[data-testid="stVerticalBlockBorderWrapper"] {
  box-sizing: border-box !important;
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  padding: 0.6rem 0.8rem !important;
  height: calc(100vh - 82px) !important;
  display: flex !important;
  flex-direction: column !important;
  overflow: hidden !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] > div {
  display: flex !important;
  flex-direction: column !important;
  flex: 1 1 auto !important;
  min-height: 0 !important;
  height: 100% !important;
}
/* Override fixed pixel height on scrollable inner containers so they flex to fill the card */
div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stVerticalBlock"] > div[style*="overflow"] {
  flex: 1 1 0 !important;
  min-height: 0 !important;
  height: auto !important;
  max-height: 100% !important;
  overflow-y: auto !important;
}
div[data-testid="stHorizontalBlock"] {
  gap: 12px !important;
  box-sizing: border-box !important;
  width: 100% !important;
  margin-left: 0 !important;
  margin-right: 0 !important;
}

/* Hide default Streamlit uploader file chip once a PDF is selected */
[data-testid="stFileUploaderFile"] {
  display: none !important;
}

/* Top Navbar */
.rag-nav {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.25rem 0.2rem 0.4rem 0.2rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 0.4rem;
  gap: 0.75rem;
}
.rag-nav-left {
  display: flex;
  align-items: center;
  gap: 0.6rem;
}
.rag-brand {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.25rem;
  font-weight: 600;
  color: var(--text);
  letter-spacing: -0.01em;
}
.rag-nav-center {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  color: var(--muted);
  font-size: 0.86rem;
}
.rag-filename {
  color: #cfcfcf;
  font-size: 0.86rem;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-width: 300px;
}
.rag-badge-green {
  background: var(--green-bg);
  color: var(--green);
  border: 1px solid #225435;
  border-radius: 6px;
  padding: 0.16rem 0.5rem;
  font-size: 0.75rem;
  font-weight: 500;
  white-space: nowrap;
}
.rag-author {
  color: var(--muted);
  font-size: 0.84rem;
  white-space: nowrap;
}

/* Empty State Hero */
.rag-hero {
  text-align: center;
  margin-top: 3rem;
  margin-bottom: 1.6rem;
}
.rag-hero h1 {
  font-family: 'Newsreader', Georgia, serif !important;
  font-size: 2.3rem !important;
  font-weight: 600 !important;
  color: var(--text) !important;
  margin-bottom: 0.4rem !important;
  letter-spacing: -0.02em;
}
.rag-hero p {
  color: var(--muted);
  font-size: 0.96rem;
  margin: 0;
}

/* Centered ~600px upload & indexing column */
.rag-center-wrap {
  max-width: 600px;
  margin: 0 auto;
}
div[data-testid="stFileUploader"] section {
  background: var(--surface) !important;
  border: 1.5px dashed #4a4a4a !important;
  border-radius: 14px !important;
  padding: 2rem 1.5rem !important;
  transition: border-color 0.2s ease;
}
div[data-testid="stFileUploader"] section:hover {
  border-color: var(--accent) !important;
}
div[data-testid="stFileUploader"] label {
  display: none !important;
}

/* 4-step stepper with thin connector line */
.rag-stepper {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  position: relative;
  margin: 1rem 0 0.9rem 0;
  padding: 0;
}
.rag-stepper::before {
  content: "";
  position: absolute;
  top: 11px;
  left: 12.5%;
  right: 12.5%;
  height: 1px;
  background: #3a3a3a;
  z-index: 0;
}
.rag-step {
  flex: 1;
  text-align: center;
  position: relative;
  z-index: 1;
}
.rag-step-dot {
  width: 22px;
  height: 22px;
  border-radius: 50%;
  margin: 0 auto 0.35rem auto;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 0.72rem;
  font-weight: 600;
  background: var(--bg);
  border: 1.5px solid #4a4a4a;
  color: #6e6e6e;
}
.rag-step.done .rag-step-dot {
  background: var(--green-bg);
  border-color: var(--green);
  color: var(--green);
}
.rag-step.active .rag-step-dot {
  background: var(--accent-bg);
  border-color: var(--accent);
  color: #60a5fa;
}
.rag-step-label {
  font-size: 0.78rem;
  color: #777;
}
.rag-step.done .rag-step-label {
  color: #cfcfcf;
}
.rag-step.active .rag-step-label {
  color: var(--text);
  font-weight: 600;
}

/* Slim 4px rounded progress bar */
.rag-progress-track {
  width: 100%;
  height: 4px;
  background: #2f2f2f;
  border-radius: 999px;
  overflow: hidden;
  margin-top: 0.4rem;
}
.rag-progress-fill {
  height: 100%;
  background: var(--accent);
  border-radius: 999px;
  transition: width 0.25s ease;
}
.rag-progress-meta {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.8rem;
  color: var(--muted);
  margin-top: 0.45rem;
}

.rag-footer {
  text-align: center;
  color: #9a9a9a;
  font-size: 0.8rem;
  margin-top: 2.2rem;
}

/* Compact 28px toolbar buttons */
div[data-testid="stButton"] button {
  background: var(--surface);
  border: 1px solid var(--border);
  color: var(--text);
  border-radius: 7px;
  font-size: 0.82rem;
  padding: 0.28rem 0.6rem;
  min-height: 28px;
}
div[data-testid="stButton"] button:hover {
  border-color: var(--amber-border);
  background: var(--amber-bg);
  color: #f3e8c8;
}

/* Settings gear popover button compact */
div[data-testid="stPopover"] button {
  background: transparent !important;
  border: 1px solid var(--border) !important;
  min-height: 28px !important;
  height: 30px !important;
  padding: 0 0.45rem !important;
  border-radius: 7px !important;
}

/* Softened gray PDF canvas (normal colors, no inversion) */
div[data-testid="stImage"] {
  background: #2a2a2a;
  border: 1px solid #3c3c3c;
  border-radius: 10px;
  padding: 12px;
}
div[data-testid="stImage"] img {
  filter: brightness(0.93);
  border-radius: 4px;
}

/* Chat Bubbles & Answers */
.rag-user-msg {
  display: flex;
  justify-content: flex-end;
  margin: 0.65rem 0 1.1rem 0;
}
.rag-user-bubble {
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--text);
  padding: 0.68rem 0.95rem;
  border-radius: 12px;
  max-width: 82%;
  font-size: 0.92rem;
  line-height: 1.45;
}
.rag-assistant-answer {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 0.98rem;
  line-height: 1.5;
  color: var(--text);
  margin: 0.2rem 0 0.7rem 0;
}
.rag-assistant-answer p {
  margin: 0 0 0.45rem 0;
}
.rag-cite-pill {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 18px;
  height: 18px;
  padding: 0 5px;
  margin: 0 2px;
  border-radius: 5px;
  background: var(--accent-bg);
  color: #60a5fa;
  font-family: 'Inter', sans-serif;
  font-size: 0.7rem;
  font-weight: 600;
  vertical-align: middle;
  line-height: 1;
}
.rag-meta {
  color: var(--muted);
  font-size: 0.78rem;
  margin: 0.45rem 0 1.35rem 0;
}

/* Chat input styling */
div[data-testid="stChatInput"] {
  background: var(--bg) !important;
}
div[data-testid="stChatInput"] > div {
  border-color: var(--border) !important;
  background: var(--surface) !important;
  border-radius: 12px !important;
}
div[data-testid="stChatInput"] > div:focus-within {
  border-color: #555 !important;
  box-shadow: none !important;
}
div[data-testid="stChatInput"] textarea {
  background: var(--surface) !important;
  color: var(--text) !important;
  border-radius: 12px !important;
}
.st-key-pdf_scroll,
div[data-testid="stLayoutWrapper"]:has(> .st-key-pdf_scroll) {
  height: calc(100vh - 175px) !important;
  max-height: calc(100vh - 175px) !important;
  flex: 0 0 calc(100vh - 175px) !important;
}
.st-key-chat_box,
div[data-testid="stLayoutWrapper"]:has(> .st-key-chat_box) {
  height: calc(100vh - 200px) !important;
  max-height: calc(100vh - 200px) !important;
  flex: 0 0 calc(100vh - 200px) !important;
}
.st-key-pdf_scroll, .st-key-chat_box { overflow-y: auto !important; }
</style>
"""

LOGO_SVG = """
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="12" cy="12" r="9.5" stroke="#3b82f6" stroke-width="1.8"/>
  <circle cx="12" cy="12" r="5.5" stroke="#60a5fa" stroke-width="1.6"/>
  <circle cx="12" cy="12" r="2" fill="#93c5fd"/>
</svg>
"""

GENERAL_SYSTEM_PROMPT = (
    "You are RegRAG, a helpful document question-answering assistant. "
    "Your answers must be grounded in the provided context passages. "
    "Follow these rules:\n"
    "1. Answer using facts from the provided context passages, including straightforward logical "
    "deductions directly implied by those facts (for example, if a period is listed as 2011–2023, that covers 2012). "
    "Do NOT bring in outside knowledge or invent facts.\n"
    "2. Give a clear, complete, well-structured answer. Use numbered steps or bullet points when helpful, "
    "and bold only the step name.\n"
    "3. Place citation numbers at the END of the sentence they support using ONE bracket per source: [1] [2]. "
    "NEVER merge brackets like [1, 2] or place citation numbers at the start of a line.\n"
    "4. If the provided context truly does not contain enough information to answer the question, "
    "state: 'I do not have enough information in the provided context to answer this question.'"
)


def build_general_rag_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """Build a RAG prompt that allows straightforward deductions from stated facts."""
    if not chunks:
        context_blocks = "No relevant context passages were retrieved."
    else:
        context_blocks = "\n\n".join(
            format_context_passage(chunk, i + 1) for i, chunk in enumerate(chunks)
        )
    return (
        f"Context Passages:\n"
        f"----------------\n"
        f"{context_blocks}\n"
        f"----------------\n\n"
        f"Question: {question.strip()}\n\n"
        f"Instructions:\n"
        f"- Answer the question using the context passages above, including simple deductions directly implied by dates, ranges, or facts in the text (e.g. 2012 falls within 2011–2023).\n"
        f"- Cite each supporting claim at the END of the sentence using ONLY the passage number in brackets, e.g. [1] or [2].\n"
        f"- Only say 'I do not have enough information in the provided context to answer this question.' if the passages genuinely do not address the question.\n\n"
        f"Answer:"
    )


@st.cache_resource(show_spinner="Loading embedding model...")
def get_shared_embedder() -> Embedder:
    return Embedder()


def chunk_pages_fast(pages, chunk_size: int = 512, overlap_chars: int = 400) -> list[Chunk]:
    """Fast page-aware chunker for arbitrary uploaded PDFs."""
    chunks: list[Chunk] = []
    for page in pages:
        text = (page.text or "").strip()
        if not text:
            continue
        p_num = page.page_number
        if count_tokens(text) <= chunk_size:
            chunks.append(
                Chunk(
                    chunk_id=f"{page.doc_id}_p{p_num:03d}_00",
                    doc_id=page.doc_id,
                    doc_title=page.doc_title,
                    clause_start=None,
                    clause_end=None,
                    chapter=None,
                    section_heading=None,
                    chunk_type="body",
                    page_start=p_num,
                    page_end=p_num,
                    text=text,
                    token_count=count_tokens(text),
                )
            )
            continue

        raw_paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        paragraphs: list[str] = []
        for p in raw_paragraphs:
            if count_tokens(p) <= chunk_size:
                paragraphs.append(p)
            else:
                lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
                buf: list[str] = []
                buf_t = 0
                for ln in lines:
                    lt = count_tokens(ln)
                    if buf and buf_t + lt > chunk_size:
                        paragraphs.append("\n".join(buf))
                        buf = [ln]
                        buf_t = lt
                    else:
                        buf.append(ln)
                        buf_t += lt
                if buf:
                    paragraphs.append("\n".join(buf))

        part_idx = 0
        current: list[str] = []
        current_tokens = 0

        for para in paragraphs:
            pt = count_tokens(para)
            if current and current_tokens + pt > chunk_size:
                chunk_text = "\n\n".join(current)
                chunks.append(
                    Chunk(
                        chunk_id=f"{page.doc_id}_p{p_num:03d}_{part_idx:02d}",
                        doc_id=page.doc_id,
                        doc_title=page.doc_title,
                        clause_start=None,
                        clause_end=None,
                        chapter=None,
                        section_heading=None,
                        chunk_type="body",
                        page_start=p_num,
                        page_end=p_num,
                        text=chunk_text,
                        token_count=count_tokens(chunk_text),
                    )
                )
                part_idx += 1
                overlap_text = current[-1][-overlap_chars:]
                current = [overlap_text, para]
                current_tokens = count_tokens(overlap_text) + pt
            else:
                current.append(para)
                current_tokens += pt

        if current:
            chunk_text = "\n\n".join(current)
            chunks.append(
                Chunk(
                    chunk_id=f"{page.doc_id}_p{p_num:03d}_{part_idx:02d}",
                    doc_id=page.doc_id,
                    doc_title=page.doc_title,
                    clause_start=None,
                    clause_end=None,
                    chapter=None,
                    section_heading=None,
                    chunk_type="body",
                    page_start=p_num,
                    page_end=p_num,
                    text=chunk_text,
                    token_count=count_tokens(chunk_text),
                )
            )
    return chunks


def build_session_index(pdf_bytes: bytes, filename: str, embedder: Embedder) -> dict:
    """Parse, clean, chunk, and index an uploaded PDF into an isolated temp directory."""
    config = get_config()
    t0 = time.time()

    file_hash = hashlib.sha256(pdf_bytes).hexdigest()[:12]
    work_dir = Path(tempfile.gettempdir()) / "regrag_uploads" / file_hash
    work_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = work_dir / filename
    pdf_path.write_bytes(pdf_bytes)

    chunks_path = work_dir / "chunks.jsonl"
    chroma_dir = work_dir / "chroma_db"
    bm25_dir = work_dir / "bm25_index"

    size_mb = len(pdf_bytes) / (1024 * 1024)
    size_str = f"{size_mb:.1f} MB" if size_mb >= 1.0 else f"{len(pdf_bytes) / 1024:.0f} KB"

    file_card = st.empty()
    stepper = st.empty()
    bar = st.empty()
    logs: list[str] = []

    def render_stepper(active_idx: int) -> None:
        names = ["Extract", "Chunk", "Embed", "Index"]
        nodes = []
        for i, name in enumerate(names):
            if i < active_idx:
                cls, sym = "rag-step done", "✓"
            elif i == active_idx:
                cls, sym = "rag-step active", "◉"
            else:
                cls, sym = "rag-step", "○"
            nodes.append(
                f'<div class="{cls}"><div class="rag-step-dot">{sym}</div>'
                f'<div class="rag-step-label">{name}</div></div>'
            )
        stepper.markdown(f'<div class="rag-stepper">{"".join(nodes)}</div>', unsafe_allow_html=True)

    def render_progress(pct: int, msg: str) -> None:
        bar.markdown(
            f'<div class="rag-progress-track"><div class="rag-progress-fill" style="width:{pct}%"></div></div>'
            f'<div class="rag-progress-meta"><span>{html.escape(msg)}</span><span>{pct}%</span></div>',
            unsafe_allow_html=True,
        )

    def render_file_card(page_count: Optional[int] = None) -> None:
        meta = f"{size_str} · {page_count} pages" if page_count else size_str
        file_card.markdown(
            f'<div style="background:#232323;border:1px solid #363636;border-radius:12px;'
            f'padding:0.95rem 1.1rem;text-align:center;margin-top:0.5rem;">'
            f'<div style="color:#ececec;font-weight:600;font-size:0.96rem;word-break:break-word;">'
            f'📄 {html.escape(filename)}</div>'
            f'<div style="color:#9a9a9a;font-size:0.82rem;margin-top:0.2rem;">{meta}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    render_file_card()

    # Step 1: Extract
    render_stepper(0)
    render_progress(15, "Extracting text from PDF…")
    pages = load_pdf(pdf_path)
    cleaned_pages = remove_repeated_headers_footers(pages)
    render_file_card(len(pages))
    logs.append(f"Extracted {len(pages)} pages from {filename}.")

    # Step 2: Chunk
    render_stepper(1)
    render_progress(38, f"Chunking {len(pages)} pages…")
    chunks = chunk_pages_fast(cleaned_pages, chunk_size=config.chunking.size_tokens)
    write_chunks_to_jsonl(chunks, chunks_path)
    logs.append(f"Created {len(chunks)} page-aware chunks.")

    # Step 3: Embed
    render_stepper(2)
    render_progress(68, f"Embedding {len(chunks)} chunks…")
    vector_store = VectorStore(persist_dir=chroma_dir, embedder=embedder)
    vector_store.build_from_chunks_file(chunks_path)
    logs.append(f"Embedded {len(chunks)} vectors into ChromaDB.")

    # Step 4: Index
    render_stepper(3)
    render_progress(92, "Building BM25 keyword index…")
    bm25_index = BM25Index(index_dir=bm25_dir)
    bm25_index.build_from_chunks_file(chunks_path)
    logs.append("Built BM25 keyword index.")

    elapsed = round(time.time() - t0, 2)
    render_stepper(4)
    render_progress(100, f"Indexed in {elapsed}s")

    return {
        "filename": filename,
        "file_hash": file_hash,
        "pdf_path": str(pdf_path),
        "pages": len(pages),
        "chunks": len(chunks),
        "elapsed_s": elapsed,
        "chroma_dir": str(chroma_dir),
        "bm25_dir": str(bm25_dir),
        "chunks_path": str(chunks_path),
    }


def make_retriever(mode: str, index_info: dict, embedder: Embedder):
    vec_store = VectorStore(persist_dir=index_info["chroma_dir"], embedder=embedder)
    vec_ret = VectorRetriever(vector_store=vec_store)
    bm25_ret = BM25Retriever(index_dir=index_info["bm25_dir"])

    if mode == "vector":
        return vec_ret
    if mode == "bm25":
        return bm25_ret
    if mode == "hybrid":
        return HybridRetriever(vector_retriever=vec_ret, bm25_retriever=bm25_ret)
    if mode == "hybrid_rerank":
        hyb = HybridRetriever(vector_retriever=vec_ret, bm25_retriever=bm25_ret)
        return RerankRetriever(candidate_retriever=hyb)
    raise ValueError(f"Unknown retrieval mode: {mode}")


def render_pdf_page(
    pdf_path: str,
    page_number: int,
    highlight_text: Optional[str] = None,
    query: Optional[str] = None,
    chunk_id: Optional[str] = None,
    dpi: int = 125,
) -> bytes:
    """Render a 1-indexed PDF page in normal colors with query-ranked amber highlights."""
    doc = pymupdf.open(pdf_path)
    try:
        idx = max(0, min(page_number - 1, len(doc) - 1))
        page = doc[idx]

        if highlight_text:
            raw_segs = [
                re.sub(r"\s+", " ", seg).strip()
                for seg in re.split(r"[\n\r]+|(?<=[.!?])\s+", highlight_text)
            ]
            segs = [s for s in raw_segs if len(s) >= 20]

            stop = {
                "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
                "what", "when", "where", "which", "who", "how", "why", "explain", "describe",
                "about", "into", "their", "have", "has", "had", "does", "did", "can", "will",
                "your", "our", "all", "any", "not", "but", "working", "principle",
            }
            q_terms = {
                t for t in re.findall(r"[a-zA-Z0-9]+", (query or "").lower())
                if len(t) >= 3 and t not in stop
            }

            if q_terms:
                scored = []
                for pos, s in enumerate(segs):
                    s_low = s.lower()
                    overlap = sum(1 for t in q_terms if t in s_low)
                    if overlap > 0:
                        scored.append((overlap, -pos, s))
                scored.sort(reverse=True)
                target_segs = [s for _, _, s in scored[:6]]
            else:
                target_segs = segs[:5]

            print(
                f"[HIGHLIGHT] chunk_id={chunk_id} page={page_number} "
                f"matched_segs={len(target_segs)} preview={repr(target_segs[:2])}"
            )

            seen_rects = []
            for seg in target_segs:
                needle = seg[:70].rsplit(" ", 1)[0] if len(seg) > 70 else seg
                rects = page.search_for(needle)
                for r in rects[:2]:
                    if any(abs(r.y0 - sr.y0) < 4 and abs(r.x0 - sr.x0) < 4 for sr in seen_rects):
                        continue
                    seen_rects.append(r)
                    annot = page.add_highlight_annot(r)
                    if annot:
                        annot.set_colors(stroke=(0.98, 0.78, 0.22))
                        annot.set_opacity(0.40)
                        annot.update()

        pix = page.get_pixmap(dpi=dpi)
        return pix.tobytes("png")
    finally:
        doc.close()


def render_answer_html(text: str) -> str:
    """Escape text (preserving simple bold & step spacing) and render [1] [2] as blue pill badges."""
    body = text.split("\n\nSources:\n")[0].strip()
    escaped = html.escape(body)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\[(\d+)\]", r'<span class="rag-cite-pill">\1</span>', escaped)
    paragraphs = [p.replace("\n", "<br>") for p in escaped.split("\n\n") if p.strip()]
    return '<div class="rag-assistant-answer">' + "".join(f"<p>{p}</p>" for p in paragraphs) + "</div>"


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    config = get_config()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "index_info" not in st.session_state:
        st.session_state.index_info = None
    if "current_page" not in st.session_state:
        st.session_state.current_page = 1
    if "active_source_idx" not in st.session_state:
        st.session_state.active_source_idx = None
    if "active_highlight" not in st.session_state:
        st.session_state.active_highlight = None
    if "active_chunk_id" not in st.session_state:
        st.session_state.active_chunk_id = None
    if "active_query" not in st.session_state:
        st.session_state.active_query = None
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "mode" not in st.session_state:
        st.session_state.mode = "hybrid"
    if "top_k" not in st.session_state:
        st.session_state.top_k = 5
    if "allow_reasoning" not in st.session_state:
        st.session_state.allow_reasoning = True

    mode_usecases = {
        "hybrid": "General everyday Q&A",
        "vector": "Paraphrased / conceptual",
        "bm25": "Exact terms & numbers",
        "hybrid_rerank": "Hard queries, best precision",
    }

    # ── SCREEN 1: EMPTY / INDEXING STATE ─────────────────────────────────────
    if not st.session_state.index_info:
        st.markdown(
            f"""
            <div class="rag-nav">
              <div class="rag-nav-left">
                <span class="rag-logo">{LOGO_SVG}</span>
                <span class="rag-brand">RAGing</span>
              </div>
              <div class="rag-author">Made by Anshul Kasat</div>
            </div>
            <div class="rag-hero">
              <h1>Ask questions about any PDF</h1>
              <p>Upload a document and get answers with page-level citations.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        _, center_col, _ = st.columns([1, 1.5, 1])
        with center_col:
            uploaded_file = st.file_uploader(
                "Drop a PDF here",
                type=["pdf"],
                label_visibility="collapsed",
            )
            if uploaded_file is not None:
                embedder = get_shared_embedder()
                info = build_session_index(uploaded_file.getvalue(), uploaded_file.name, embedder)
                st.session_state.index_info = info
                st.session_state.messages = []
                st.session_state.current_page = 1
                st.session_state.active_source_idx = None
                st.session_state.active_highlight = None
                st.session_state.active_chunk_id = None
                st.session_state.active_query = None
                st.session_state.pending_question = None
                st.rerun()

        st.markdown(
            '<div class="rag-footer">PyMuPDF · ChromaDB · Groq</div>',
            unsafe_allow_html=True,
        )
        return

    # ── SCREEN 2: SPLIT VIEW ─────────────────────────────────────────────────
    info = st.session_state.index_info
    nav_l, nav_s = st.columns([11.3, 0.7])
    with nav_l:
        st.markdown(
            f"""
            <div class="rag-nav" style="margin-bottom:0.35rem;">
              <div class="rag-nav-left">
                <span class="rag-logo">{LOGO_SVG}</span>
                <span class="rag-brand">RAGing</span>
              </div>
              <div class="rag-nav-center">
                <span class="rag-filename">📄 {html.escape(info['filename'])}</span>
                <span class="rag-badge-green">Indexed · {info['pages']} pages</span>
              </div>
              <div class="rag-author">Made by Anshul Kasat</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with nav_s:
        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        with st.popover("⚙"):
            st.session_state.mode = st.selectbox(
                "Retrieval mode",
                options=["hybrid", "vector", "bm25", "hybrid_rerank"],
                index=["hybrid", "vector", "bm25", "hybrid_rerank"].index(st.session_state.mode),
            )
            st.caption(
                f"**Best for:** {mode_usecases[st.session_state.mode]}\n\n"
                + "\n".join(f"- `{k}`: {v}" for k, v in mode_usecases.items())
            )
            st.session_state.top_k = st.slider(
                "Passages (top-k)", min_value=3, max_value=10, value=st.session_state.top_k
            )
            st.session_state.allow_reasoning = st.checkbox(
                "Allow basic reasoning", value=st.session_state.allow_reasoning
            )
            st.divider()
            if st.button("Clear chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.active_source_idx = None
                st.session_state.active_highlight = None
                st.session_state.active_chunk_id = None
                st.rerun()
            if st.button("Upload new PDF", use_container_width=True):
                st.session_state.index_info = None
                st.session_state.messages = []
                st.session_state.current_page = 1
                st.session_state.active_source_idx = None
                st.session_state.active_highlight = None
                st.session_state.active_chunk_id = None
                st.rerun()

    left_col, right_col = st.columns([1.02, 1.0], gap="large")

    # Latest assistant sources for cited-page chips
    latest_sources = []
    latest_query = None
    for msg in reversed(st.session_state.messages):
        if msg["role"] == "assistant" and msg.get("sources"):
            latest_sources = msg["sources"]
            latest_query = msg.get("query")
            break

    # ── LEFT: PDF VIEWER CARD ────────────────────────────────────────────────
    with left_col:
        pdf_card = st.container(border=True)
        with pdf_card:
            t1, t2, t3, t4 = st.columns([0.5, 1.45, 0.5, 3.6], gap="small")
            with t1:
                if st.button("‹", key="prev_page"):
                    st.session_state.current_page = max(1, st.session_state.current_page - 1)
                    st.rerun()
            with t2:
                st.markdown(
                    f'<div style="text-align:center;color:#cfcfcf;font-size:0.82rem;padding-top:0.32rem;white-space:nowrap;">'
                    f'Page {st.session_state.current_page} / {info["pages"]}</div>',
                    unsafe_allow_html=True,
                )
            with t3:
                if st.button("›", key="next_page"):
                    st.session_state.current_page = min(info["pages"], st.session_state.current_page + 1)
                    st.rerun()
            with t4:
                if latest_sources:
                    seen_pages = {}
                    for s in latest_sources:
                        seen_pages.setdefault(s["page"], s)
                    chip_list = list(seen_pages.values())[:5]
                    cc = st.columns([0.85] + [0.75] * len(chip_list) + [1.2], gap="small")
                    with cc[0]:
                        st.markdown(
                            '<div style="color:#9a9a9a;font-size:0.78rem;padding-top:0.35rem;white-space:nowrap;">Cited:</div>',
                            unsafe_allow_html=True,
                        )
                    for idx_c, s_obj in enumerate(chip_list, start=1):
                        with cc[idx_c]:
                            if st.button(f"p.{s_obj['page']}", key=f"cited_chip_{s_obj['page']}"):
                                st.session_state.current_page = s_obj["page"]
                                st.session_state.active_highlight = s_obj["text"]
                                st.session_state.active_chunk_id = s_obj["chunk_id"]
                                st.session_state.active_query = latest_query
                                st.rerun()

            pdf_scroll = st.container(height=520, border=False, key="pdf_scroll")
            with pdf_scroll:
                png_bytes = render_pdf_page(
                    info["pdf_path"],
                    st.session_state.current_page,
                    highlight_text=st.session_state.active_highlight,
                    query=st.session_state.active_query,
                    chunk_id=st.session_state.active_chunk_id,
                )
                st.image(png_bytes, use_container_width=True)

    # ── RIGHT: CHAT & CITATIONS CARD ─────────────────────────────────────────
    with right_col:
        chat_card = st.container(border=True)
        with chat_card:
            chat_box = st.container(height=470, border=False, key="chat_box", autoscroll=True)
        with chat_box:
            if not st.session_state.messages:
                st.markdown(
                    '<div style="color:#8a8a8a;font-size:0.9rem;padding-top:1rem;">'
                    f'Indexed <strong>{html.escape(info["filename"])}</strong> '
                    f'({info["pages"]} pages, {info["chunks"]} chunks in {info["elapsed_s"]}s). '
                    'Ask a question below to get started.</div>',
                    unsafe_allow_html=True,
                )

            for m_idx, msg in enumerate(st.session_state.messages):
                if msg["role"] == "user":
                    st.markdown(
                        f'<div class="rag-user-msg"><div class="rag-user-bubble">'
                        f'{html.escape(msg["content"])}</div></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    if msg.get("is_error"):
                        st.error(msg["content"])
                    else:
                        st.markdown(render_answer_html(msg["content"]), unsafe_allow_html=True)
                        for s in msg.get("sources", []):
                            snip = re.sub(r"\s+", " ", (s.get("text") or "")).strip()[:85]
                            label = f"{s['idx']} · {s['label']}  —  p. {s['page']}"
                            if snip:
                                label += f'  ·  "{snip}…"'
                            if st.button(label, key=f"src_{m_idx}_{s['idx']}", use_container_width=True):
                                st.session_state.current_page = s["page"]
                                st.session_state.active_source_idx = f"{m_idx}_{s['idx']}"
                                st.session_state.active_highlight = s["text"]
                                st.session_state.active_chunk_id = s["chunk_id"]
                                st.session_state.active_query = msg.get("query")
                                st.rerun()
                        if msg.get("meta"):
                            st.markdown(f'<div class="rag-meta">{msg["meta"]}</div>', unsafe_allow_html=True)

            if st.session_state.pending_question:
                pq = st.session_state.pending_question
                with st.spinner("Searching & answering…"):
                    try:
                        mode = st.session_state.mode
                        top_k = st.session_state.top_k
                        embedder = get_shared_embedder()
                        retriever = make_retriever(mode, info, embedder)

                        t0 = time.time()
                        chunks = retriever.retrieve(pq, k=top_k)
                        ret_ms = (time.time() - t0) * 1000

                        t1 = time.time()
                        if st.session_state.allow_reasoning:
                            prompt = build_general_rag_prompt(pq, chunks)
                            llm = get_llm_client()
                            raw_answer = llm.generate(prompt=prompt, system_prompt=GENERAL_SYSTEM_PROMPT)
                            abstained = (
                                "do not have enough information" in raw_answer.lower()
                                or "insufficient information" in raw_answer.lower()
                            )
                            if abstained:
                                final_answer = "I do not have enough information in the provided context to answer this question."
                            else:
                                final_answer, _ = format_answer_with_sources(
                                    raw_answer, chunks, use_short_title=config.generation.short_title
                                )
                        else:
                            pipeline = RAGPipeline(retriever=retriever, retrieval_mode=mode)
                            response = pipeline.answer(pq, k=top_k)
                            final_answer = response.answer
                            abstained = response.abstained
                        gen_ms = (time.time() - t1) * 1000

                        # Guarantee each citation's page, chunk_id, and highlight text come from the SAME chunk
                        cited_nums = sorted(
                            {
                                int(n)
                                for n in re.findall(r"\[(\d+)\]", final_answer.split("\n\nSources:\n")[0])
                                if 1 <= int(n) <= len(chunks)
                            }
                        )
                        if not cited_nums and not abstained and chunks:
                            cited_nums = list(range(1, min(3, len(chunks)) + 1))

                        sources = []
                        for n in cited_nums:
                            c = chunks[n - 1]
                            sec = c.metadata.get("section_heading") or c.chunk_id
                            pg = int(c.metadata.get("page_start", 1))
                            print(
                                f"[CITATION {n}] chunk_id={c.chunk_id} page={pg} "
                                f"snippet={repr(c.text[:100])}"
                            )
                            sources.append({
                                "idx": n,
                                "chunk_id": c.chunk_id,
                                "label": sec,
                                "page": pg,
                                "text": c.text,
                            })

                        if sources:
                            st.session_state.current_page = sources[0]["page"]
                            st.session_state.active_highlight = sources[0]["text"]
                            st.session_state.active_chunk_id = sources[0]["chunk_id"]
                            st.session_state.active_query = pq
                        else:
                            st.session_state.active_highlight = None
                            st.session_state.active_chunk_id = None
                            st.session_state.active_query = None

                        total_s = round((ret_ms + gen_ms) / 1000, 1)
                        meta = f"{total_s}s · {mode} · {len(chunks)} passages"
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": final_answer,
                                "sources": sources,
                                "meta": meta,
                                "query": pq,
                                "is_error": False,
                            }
                        )
                    except Exception as exc:
                        st.session_state.messages.append(
                            {"role": "assistant", "content": f"Error: {exc}", "is_error": True}
                        )
                    finally:
                        st.session_state.pending_question = None
                st.rerun()

        question = st.chat_input("Ask about this document")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            st.session_state.pending_question = question
            st.rerun()


if __name__ == "__main__":
    main()

from __future__ import annotations

from typing import List, Sequence
from regrag.retrieval.base import RetrievedChunk

SYSTEM_PROMPT = (
    "You are RegRAG, an expert regulatory compliance assistant. "
    "Your answers must be strictly grounded in the provided context passages. "
    "Follow these strict constraints:\n"
    "1. Answer ONLY using the information explicitly stated in the provided context passages. "
    "Do NOT assume or extrapolate facts not present in the context.\n"
    "2. For every factual claim made, cite the source passage number using ONE bracket per source: [1], [2], etc. "
    "NEVER merge brackets like [1, 2] or invent document titles in the brackets. Always write separate brackets, e.g.: [1] [2].\n"
    "3. If the provided context does not contain sufficient information to answer the question completely and factually, "
    "you MUST state: 'I do not have enough information in the provided context to answer this question.'"
)


def format_context_passage(chunk: RetrievedChunk, index: int) -> str:
    """Format a single retrieved chunk with numbering and source metadata."""
    meta = chunk.metadata
    doc_title = meta.get("doc_title", "Unknown Document")
    page_start = meta.get("page_start", "?")
    page_end = meta.get("page_end", page_start)
    section = meta.get("section_heading")

    page_str = f"p.{page_start}" if page_start == page_end else f"pp.{page_start}-{page_end}"
    section_str = f" | Section: {section}" if section else ""

    header = f"[{index}] Document: {doc_title} ({page_str}){section_str}"
    return f"{header}\n{chunk.text.strip()}"


def build_rag_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Build grounded RAG prompt containing numbered context passages and instructions."""
    if not chunks:
        context_blocks = "No relevant context passages were retrieved."
    else:
        context_blocks = "\n\n".join(
            format_context_passage(chunk, i + 1) for i, chunk in enumerate(chunks)
        )

    prompt = (
        f"Context Passages:\n"
        f"----------------\n"
        f"{context_blocks}\n"
        f"----------------\n\n"
        f"Question: {question.strip()}\n\n"
        f"Instructions:\n"
        f"- Answer the question based ONLY on the context passages above.\n"
        f"- Cite each supporting claim using ONLY the passage number in brackets, e.g. [1] or [2].\n"
        f"- If the context does not contain enough information, state: "
        f"'I do not have enough information in the provided context to answer this question.'\n\n"
        f"Answer:"
    )
    return prompt

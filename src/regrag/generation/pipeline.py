from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add src to sys.path for direct execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from regrag.config import get_config
from regrag.generation.llm import LLMClient, get_llm_client
from regrag.generation.prompts import SYSTEM_PROMPT, build_rag_prompt
from regrag.retrieval.base import RetrievedChunk, Retriever
from regrag.retrieval.registry import get_retriever


@dataclass
class Citation:
    doc_title: str
    page: int
    chunk_id: str
    snippet: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_title": self.doc_title,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "snippet": self.snippet,
        }


@dataclass
class RAGResponse:
    answer: str
    citations: List[Citation] = field(default_factory=list)
    retrieval_mode: str = "vector"
    abstained: bool = False
    model: str = ""
    latency_ms: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "retrieval_mode": self.retrieval_mode,
            "abstained": self.abstained,
            "model": self.model,
            "latency_ms": self.latency_ms,
        }


def format_answer_with_sources(
    raw_answer: str,
    chunks: Sequence[RetrievedChunk],
    use_short_title: bool = False,
) -> tuple[str, List[Citation]]:
    """Format inline citations to [1] [2] (sorted, deduped) and build Sources block.
    
    Returns:
        (formatted_answer, citations_list)
    """
    import re
    if not chunks:
        return raw_answer.strip(), []

    chunk_map = {i + 1: c for i, c in enumerate(chunks)}
    referenced_indices = set()

    # Normalize bracket groupings like [1, 2] -> [1] [2]
    def expand_multi(match):
        inner = match.group(1)
        parts = [p.strip() for p in inner.split(",") if p.strip().isdigit()]
        if parts and len(parts) == len([p for p in inner.split(",") if p.strip()]):
            return " ".join(f"[{p}]" for p in parts)
        return match.group(0)

    text = re.sub(r"\[([0-9,\s]+)\]", expand_multi, raw_answer)

    # Match clusters of bracketed citations: e.g. [2][1] or [1] [2]
    # We match [n] optionally followed by whitespace and more [m]
    def replace_cluster(match):
        cluster_text = match.group(0)
        nums = [int(n) for n in re.findall(r'\[(\d+)\]', cluster_text) if int(n) in chunk_map]
        if not nums:
            return cluster_text
        for n in nums:
            referenced_indices.add(n)
        unique_sorted = sorted(set(nums))
        return " " + " ".join(f"[{n}]" for n in unique_sorted) + " "

    cleaned_answer = re.sub(r'(?:\[\d+\]\s*)+', replace_cluster, text)
    # Fix spacing before punctuation if an extra space was introduced
    cleaned_answer = re.sub(r'\s+([.,;:!?])', r'\1', cleaned_answer)
    cleaned_answer = re.sub(r'[ \t]+', ' ', cleaned_answer).strip()

    # If no cluster matched but there are bracketed numbers
    if not referenced_indices:
        for m in re.finditer(r'\[(\d+)\]', raw_answer):
            n = int(m.group(1))
            if n in chunk_map:
                referenced_indices.add(n)

    citations: List[Citation] = []
    sources_lines = []

    for idx in sorted(referenced_indices):
        c = chunk_map[idx]
        title = c.metadata.get("doc_title", "Unknown")
        short_title = c.metadata.get("short_title", title)
        effective_title = short_title if use_short_title else title

        p_start = c.metadata.get("page_start", 1)
        p_end = c.metadata.get("page_end", p_start)
        p_str = f"p.{p_start}" if p_start == p_end else f"pp.{p_start}-{p_end}"

        cl_start = c.metadata.get("clause_start")
        cl_end = c.metadata.get("clause_end", cl_start)
        if cl_start is not None and cl_end is not None:
            cl_str = f"cl.{cl_start}" if cl_start == cl_end else f"cl.{cl_start}-{cl_end}"
        elif cl_start is not None:
            cl_str = f"cl.{cl_start}"
        else:
            cl_str = "cl.N/A"

        chunk_type = c.metadata.get("chunk_type", "body")
        chunk_id = c.chunk_id

        citations.append(
            Citation(
                doc_title=effective_title,
                page=p_start,
                chunk_id=chunk_id,
                snippet=c.text[:200] + "..." if len(c.text) > 200 else c.text,
            )
        )
        sources_lines.append(f"[{idx}] {effective_title}, {p_str}, {cl_str}, {chunk_type}, {chunk_id}")

    if sources_lines:
        formatted_answer = f"{cleaned_answer}\n\nSources:\n" + "\n".join(sources_lines)
    else:
        formatted_answer = cleaned_answer

    return formatted_answer, citations


class RAGPipeline:
    """End-to-end question answering pipeline with retrieval, confidence gate, and generation."""

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        llm_client: Optional[LLMClient] = None,
        retrieval_mode: Optional[str] = None,
    ):
        config = get_config()
        self.retrieval_mode = retrieval_mode or config.retrieval.mode
        self.retriever = retriever or get_retriever(self.retrieval_mode)
        self.llm_client = llm_client
        self.abstention_enabled = config.abstention.enabled
        # Mode-specific threshold with fallback to min_score
        mode_threshold = config.abstention.thresholds.get(self.retrieval_mode)
        self.min_score = mode_threshold if mode_threshold is not None else config.abstention.min_score
        self.short_title = getattr(config.generation, "short_title", False)

    def _get_llm(self) -> LLMClient:
        if self.llm_client is None:
            self.llm_client = get_llm_client()
        return self.llm_client

    def answer(self, question: str, k: Optional[int] = None) -> RAGResponse:
        """Execute retrieval -> confidence check -> grounded generation."""
        latency: Dict[str, float] = {"retrieval": 0.0, "rerank": 0.0, "generation": 0.0}
        config = get_config()
        model_name = getattr(self.llm_client, "model", config.generation.model)

        # 1. Retrieval
        t0 = time.time()
        chunks: List[RetrievedChunk] = self.retriever.retrieve(question, k=k)
        latency["retrieval"] = round((time.time() - t0) * 1000, 2)

        # 2. Confidence / Abstention check
        top_score = chunks[0].score if chunks else -1.0
        if not chunks or (self.abstention_enabled and top_score < self.min_score):
            return RAGResponse(
                answer="I do not have enough information in the provided context to answer this question.",
                citations=[],
                retrieval_mode=self.retrieval_mode,
                abstained=True,
                model=model_name,
                latency_ms=latency,
            )

        # 3. Generation
        t1 = time.time()
        prompt = build_rag_prompt(question, chunks)
        llm = self._get_llm()
        raw_answer = llm.generate(prompt=prompt, system_prompt=SYSTEM_PROMPT)
        latency["generation"] = round((time.time() - t1) * 1000, 2)

        abstained = (
            "do not have enough information" in raw_answer.lower()
            or "insufficient information" in raw_answer.lower()
        )

        if abstained:
            return RAGResponse(
                answer="I do not have enough information in the provided context to answer this question.",
                citations=[],
                retrieval_mode=self.retrieval_mode,
                abstained=True,
                model=model_name,
                latency_ms=latency,
            )

        formatted_answer, citations = format_answer_with_sources(
            raw_answer,
            chunks,
            use_short_title=self.short_title,
        )

        return RAGResponse(
            answer=formatted_answer,
            citations=citations,
            retrieval_mode=self.retrieval_mode,
            abstained=False,
            model=model_name,
            latency_ms=latency,
        )


def main():
    parser = argparse.ArgumentParser(description="Query the RegRAG Q&A pipeline.")
    parser.add_argument("--question", type=str, required=True, help="The question to answer.")
    parser.add_argument(
        "--mode",
        type=str,
        default="vector",
        help="Retrieval mode (default: vector for Milestone 1).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()

    # Load config
    get_config(args.config)

    pipeline = RAGPipeline(retrieval_mode=args.mode)
    response = pipeline.answer(args.question)

    print("\n" + "=" * 60)
    print(f"Question: {args.question}")
    print(f"Retrieval Mode: {response.retrieval_mode}")
    print(f"Abstained: {response.abstained}")
    print(f"Latency: {response.latency_ms}")
    print("-" * 60)
    print(f"Answer:\n{response.answer}")
    print("-" * 60)
    if response.citations:
        print("Citations:")
        for idx, c in enumerate(response.citations, start=1):
            print(f"  [{idx}] [{c.doc_title}, p.{c.page}] (Chunk: {c.chunk_id})")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

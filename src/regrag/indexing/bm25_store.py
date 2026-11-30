from __future__ import annotations

import json
import os
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from rank_bm25 import BM25Okapi

from regrag.retrieval.base import RetrievedChunk

# Acronyms to keep intact
ACRONYMS = {"LCR", "HQLA", "ALCO", "SLS", "NSFR", "MVE", "EAR", "CRR", "SLR", "MSF", "LVPS", "RTGS", "CFP", "RMC", "MIS", "IBL", "CRAR", "TREPS", "SPV", "OBS", "NII"}

DEFAULT_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't",
    "down", "during", "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have",
    "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself", "him",
    "himself", "his", "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't",
    "it", "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself", "no", "nor",
    "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out",
    "over", "own", "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some",
    "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there",
    "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this", "those", "through", "to",
    "too", "under", "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which", "while", "who", "who's",
    "whom", "why", "why's", "with", "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've",
    "your", "yours", "yourself", "yourselves"
}


def tokenize_regulatory_text(text: str, stopwords: Optional[set[str]] = None) -> List[str]:
    """Tokenize regulatory text keeping alphanumeric tokens, clause numbers, and acronyms intact.
    
    Rules:
    - Lowercase text
    - Preserves words, digits, and parenthesized/hyphenated regulatory terms like 4(15) or cl.6
    - Strips punctuation except when part of acronyms/clauses
    - Removes stopwords if provided
    """
    if stopwords is None:
        stopwords = DEFAULT_STOPWORDS

    # Find words with optional hyphens/parenthesized numbers (e.g., "4(15)", "intra-group", "cl.6")
    tokens = re.findall(r'\d+\(\d+\)|[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*', text)
    
    result: List[str] = []
    for t in tokens:
        t_clean = t.strip().lower()
        if not t_clean:
            continue
        if t_clean in stopwords:
            continue
        result.append(t_clean)
    return result


class BM25Index:
    """Manages building, persisting, and querying BM25 index over regulatory chunks."""

    def __init__(self, index_dir: str | Path = "data/bm25_index"):
        self.index_dir = Path(index_dir)
        self.bm25: Optional[BM25Okapi] = None
        self.chunk_ids: List[str] = []
        self.chunk_records: List[Dict[str, Any]] = []

    def build_from_chunks_file(self, chunks_file: str | Path) -> int:
        """Read chunks.jsonl, tokenize, build BM25Okapi, and persist."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        chunks_path = Path(chunks_file)
        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

        records: List[Dict[str, Any]] = []
        corpus_tokens: List[List[str]] = []
        chunk_ids: List[str] = []

        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    c = json.loads(line)
                    records.append(c)
                    chunk_ids.append(c["chunk_id"])
                    tokens = tokenize_regulatory_text(c["text"])
                    corpus_tokens.append(tokens)

        self.bm25 = BM25Okapi(corpus_tokens)
        self.chunk_ids = chunk_ids
        self.chunk_records = records

        # Persist index and metadata
        with open(self.index_dir / "bm25.pkl", "wb") as f:
            pickle.dump(self.bm25, f)

        with open(self.index_dir / "records.json", "w", encoding="utf-8") as f:
            json.dump(self.chunk_records, f, ensure_ascii=False)

        return len(records)

    def load(self) -> None:
        """Load persisted BM25 index and chunk records."""
        pkl_path = self.index_dir / "bm25.pkl"
        records_path = self.index_dir / "records.json"

        if not pkl_path.exists() or not records_path.exists():
            raise FileNotFoundError(f"BM25 index not found in {self.index_dir}. Run build_index.py first.")

        with open(pkl_path, "rb") as f:
            self.bm25 = pickle.load(f)

        with open(records_path, "r", encoding="utf-8") as f:
            self.chunk_records = json.load(f)
            self.chunk_ids = [c["chunk_id"] for c in self.chunk_records]

    def search(self, query: str, k: int = 5) -> List[RetrievedChunk]:
        """Query BM25 index and return top-k RetrievedChunk objects."""
        if self.bm25 is None:
            self.load()

        tokens = tokenize_regulatory_text(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        # Get top-k indices sorted descending
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        results: List[RetrievedChunk] = []
        for rank, idx in enumerate(top_indices, start=1):
            record = self.chunk_records[idx]
            # Build metadata dict matching VectorRetriever format
            meta = {
                "chunk_id": record["chunk_id"],
                "doc_id": record.get("doc_id", "unknown"),
                "doc_title": record.get("doc_title", "Unknown"),
                "clause_start": record.get("clause_start"),
                "clause_end": record.get("clause_end"),
                "chapter": record.get("chapter"),
                "section_heading": record.get("section_heading"),
                "chunk_type": record.get("chunk_type", "body"),
                "page_start": record.get("page_start", 1),
                "page_end": record.get("page_end", 1),
                "token_count": record.get("token_count", 0),
            }
            results.append(
                RetrievedChunk(
                    chunk_id=record["chunk_id"],
                    text=record["text"],
                    metadata=meta,
                    score=float(scores[idx]),
                    rank=rank,
                )
            )
        return results

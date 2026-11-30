from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Add src to python path if executed directly
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from regrag.config import get_config
from regrag.ingestion.loader import load_pdf
from regrag.ingestion.cleaner import remove_repeated_headers_footers
from regrag.ingestion.chunker import chunk_document, write_chunks_to_jsonl, Chunk
from regrag.indexing.embedder import Embedder
from regrag.indexing.vector_store import VectorStore
from regrag.indexing.bm25_store import BM25Index


def build_index(config_path: str = "configs/default.yaml") -> None:
    """Run end-to-end: load -> clean -> chunk -> embed -> index."""
    start_time = time.time()
    config = get_config(config_path)
    print(f"[1/5] Loading configuration from {config_path}...")

    raw_dir = Path(config.paths.raw_data_dir)
    pdf_files = sorted(list(raw_dir.glob("*.pdf"))) if raw_dir.exists() else []

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {raw_dir}. Please place regulatory PDFs in {raw_dir}/ before building the index."
        )

    print(f"[2/5] Parsing and cleaning {len(pdf_files)} PDF document(s)...")
    all_chunks: list[Chunk] = []
    total_pages = 0

    for pdf in pdf_files:
        print(f"  - Reading {pdf.name}...")
        pages = load_pdf(pdf)
        total_pages += len(pages)
        cleaned_pages = remove_repeated_headers_footers(pages)
        chunks = chunk_document(
            cleaned_pages,
            chunk_size=config.chunking.size_tokens,
            chunk_overlap=config.chunking.overlap_tokens,
            overlap_sentences=config.chunking.overlap_sentences,
            exclude_annex=config.chunking.exclude_annex,
        )
        print(f"    Loaded {len(pages)} pages -> created {len(chunks)} chunks.")
        all_chunks.extend(chunks)

    print(f"[3/5] Saving {len(all_chunks)} total chunks to {config.paths.chunks_file}...")
    write_chunks_to_jsonl(all_chunks, config.paths.chunks_file)

    print(f"[4/5] Initializing embedder ({config.embedding.model})...")
    embedder = Embedder()

    print(f"[5/6] Building Chroma vector store in {config.paths.chroma_db_dir}...")
    vector_store = VectorStore(
        persist_dir=config.paths.chroma_db_dir,
        embedder=embedder,
    )
    indexed_count = vector_store.build_from_chunks_file(config.paths.chunks_file)

    print(f"[6/6] Building BM25 index in {config.paths.bm25_index_dir}...")
    bm25_index = BM25Index(index_dir=config.paths.bm25_index_dir)
    bm25_count = bm25_index.build_from_chunks_file(config.paths.chunks_file)

    elapsed = time.time() - start_time
    print(
        f"\nIndexing complete in {elapsed:.2f}s! "
        f"Indexed {indexed_count} chunks into Chroma and {bm25_count} chunks into BM25 from {total_pages} pages."
    )


def main():
    parser = argparse.ArgumentParser(description="Build the RegRAG vector index from raw PDFs.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()
    build_index(args.config)


if __name__ == "__main__":
    main()

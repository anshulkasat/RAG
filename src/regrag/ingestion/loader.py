from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Generator
import pymupdf  # PyMuPDF


@dataclass
class DocumentPage:
    doc_id: str
    doc_title: str
    page_number: int  # 1-indexed (physical PDF page index)
    text: str
    source_path: str


import yaml


def load_manifest(manifest_path: str | Path = "data/raw/manifest.yaml") -> dict[str, str]:
    """Load doc_id -> title mapping from manifest.yaml if available."""
    path = Path(manifest_path)
    titles = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "doc_id" in item and "title" in item:
                        titles[item["doc_id"]] = item["title"]
    return titles


def load_pdf(pdf_path: str | Path, manifest_path: str | Path = "data/raw/manifest.yaml") -> List[DocumentPage]:
    """Load a single PDF file page by page using PyMuPDF.

    Args:
        pdf_path: Path to the PDF file.
        manifest_path: Path to manifest.yaml defining canonical doc_title.

    Returns:
        A list of DocumentPage objects preserving physical page numbers (1-indexed).
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found at: {path}")

    doc_id = path.stem
    manifest = load_manifest(manifest_path)
    if doc_id in manifest:
        doc_title = manifest[doc_id]
    else:
        # Fallback to document stem if not in manifest
        doc_title = path.stem.replace("_", " ").replace("-", " ").strip()

    pages: List[DocumentPage] = []
    doc = pymupdf.open(str(path))
    try:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            text = page.get_text() or ""
            pages.append(
                DocumentPage(
                    doc_id=doc_id,
                    doc_title=doc_title,
                    page_number=page_idx + 1,
                    text=text,
                    source_path=str(path.resolve()),
                )
            )
    finally:
        doc.close()

    return pages


def load_all_pdfs(raw_dir: str | Path) -> Generator[DocumentPage, None, None]:
    """Yield all pages from all PDFs found in raw_dir sorted by filename."""
    dir_path = Path(raw_dir)
    if not dir_path.exists():
        return

    pdf_files = sorted(dir_path.glob("*.pdf"))
    for pdf_file in pdf_files:
        pages = load_pdf(pdf_file)
        for page in pages:
            yield page

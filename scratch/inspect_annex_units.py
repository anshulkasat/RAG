import sys
sys.path.insert(0, "src")

from regrag.ingestion.loader import load_pdf
from regrag.ingestion.cleaner import remove_repeated_headers_footers
from regrag.ingestion.chunker import parse_document_into_clauses

pages = load_pdf("data/raw/test_file.pdf")
cleaned = remove_repeated_headers_footers(pages)
units = parse_document_into_clauses(cleaned)

annex_units = [u for u in units if u.chunk_type == "annex"]
print(f"Total annex units: {len(annex_units)}")
for idx, u in enumerate(annex_units):
    print(f"Unit {idx}: pages {u.page_start}-{u.page_end} (span {u.page_end - u.page_start + 1}), heading='{u.section_heading}'")

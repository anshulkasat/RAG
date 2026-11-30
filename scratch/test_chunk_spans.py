import sys
sys.path.insert(0, "src")
sys.path.insert(0, ".")

from scratch.test_annex_page_split import parse_document_into_clauses_annex_page, cleaned
from regrag.ingestion.chunker import chunk_document
from collections import Counter

import regrag.ingestion.chunker as ch
ch.parse_document_into_clauses = parse_document_into_clauses_annex_page

chunks = ch.chunk_document(cleaned)
print(f"Total chunks: {len(chunks)}")

annex_spans = Counter()
annex_gt_2 = []
u60 = []

for c in chunks:
    if c.token_count < 60:
        u60.append(c)
    span = c.page_end - c.page_start + 1
    if c.chunk_type == "annex":
        annex_spans[span] += 1
        if span > 2:
            annex_gt_2.append(c)

print("Annex spans:")
for s in sorted(annex_spans.keys()):
    print(f"  {s} page(s): {annex_spans[s]} chunks")

print(f"\nAnnex chunks spanning > 2 pages: {len(annex_gt_2)}")
for c in annex_gt_2:
    print(f"  [{c.chunk_id}] p{c.page_start}-p{c.page_end} (span {c.page_end-c.page_start+1}), toks={c.token_count}, heading='{c.section_heading}'")

print(f"Chunks < 60 tokens: {len(u60)}")

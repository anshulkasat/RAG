import sys
sys.path.insert(0, "src")
sys.path.insert(0, ".")

from scratch.test_chunk_spans import chunks

body_spans = {}
annex_spans = {}

for c in chunks:
    span = c.page_end - c.page_start + 1
    if c.chunk_type == "body":
        body_spans[span] = body_spans.get(span, 0) + 1
    else:
        annex_spans[span] = annex_spans.get(span, 0) + 1

print("Body chunk page spans:")
for s in sorted(body_spans.keys()):
    print(f"  {s} page(s): {body_spans[s]}")

print("\nAnnex chunk page spans:")
for s in sorted(annex_spans.keys()):
    print(f"  {s} page(s): {annex_spans[s]}")

import json
from collections import Counter

with open("data/processed/chunks.jsonl", "r", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

body_spans = Counter()
annex_spans = Counter()

annex_gt_2 = []

for c in chunks:
    p_start = c["page_start"]
    p_end = c["page_end"]
    span = p_end - p_start + 1
    if c["chunk_type"] == "body":
        body_spans[span] += 1
    else:
        annex_spans[span] += 1
        if span > 2:
            annex_gt_2.append(c)

print("Body chunk page span distribution (page_end - page_start + 1):")
for s in sorted(body_spans.keys()):
    print(f"  {s} page(s): {body_spans[s]} chunks")

print("\nAnnex chunk page span distribution (page_end - page_start + 1):")
for s in sorted(annex_spans.keys()):
    print(f"  {s} page(s): {annex_spans[s]} chunks")

print(f"\nAnnex chunks spanning > 2 pages ({len(annex_gt_2)}):")
for c in annex_gt_2:
    print(f"  [{c['chunk_id']}] pages {c['page_start']}-{c['page_end']} (span {c['page_end']-c['page_start']+1}), toks={c['token_count']}, heading={c['section_heading']}")

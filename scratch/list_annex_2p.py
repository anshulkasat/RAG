import sys
sys.path.insert(0, "src")
sys.path.insert(0, ".")

from scratch.test_chunk_spans import chunks

for c in chunks:
    if c.chunk_type == "annex" and (c.page_end - c.page_start + 1) == 2:
        print(f"[{c.chunk_id}] p{c.page_start}-p{c.page_end}, toks={c.token_count}, heading={c.section_heading}")

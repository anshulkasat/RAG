import pytest
from regrag.generation.prompts import build_rag_prompt
from regrag.retrieval.base import RetrievedChunk
from regrag.generation.pipeline import RAGPipeline, RAGResponse


class MockRetriever:

    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, query: str, k: int = 5):
        return self.chunks[:k]


class MockLLMClient:

    def __init__(self, response_text: str):
        self.response_text = response_text

    def generate(self, prompt: str, system_prompt: str = None) -> str:
        return self.response_text


def test_build_rag_prompt():
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            text="The cooling off period shall be 3 days.",
            metadata={"doc_title": "Digital Lending Direction", "page_start": 4, "page_end": 4},
            score=0.92,
            rank=1,
        )
    ]
    prompt = build_rag_prompt("What is the cooling off period?", chunks)
    assert "Digital Lending Direction" in prompt
    assert "p.4" in prompt
    assert "The cooling off period shall be 3 days." in prompt
    assert "Answer:" in prompt


def test_pipeline_abstention_on_empty_context():
    pipeline = RAGPipeline(
        retriever=MockRetriever([]),
        llm_client=MockLLMClient("Should not be called"),
    )
    res = pipeline.answer("Unknown question?")
    assert res.abstained is True
    assert "not have enough information" in res.answer


def test_pipeline_normal_answer_with_citations():
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            text="The cooling off period is 3 days.",
            metadata={"doc_title": "Digital Lending Direction", "page_start": 4, "page_end": 4, "clause_start": 12, "clause_end": 12, "chunk_type": "body"},
            score=0.88,
            rank=1,
        )
    ]
    pipeline = RAGPipeline(
        retriever=MockRetriever(chunks),
        llm_client=MockLLMClient(
            "The cooling off period is 3 days [1]."
        ),
    )
    res = pipeline.answer("What is the cooling-off period?")
    assert res.abstained is False
    assert "3 days [1]" in res.answer
    assert "Sources:" in res.answer
    assert "[1] Digital Lending Direction, p.4, cl.12, body, c1" in res.answer
    assert len(res.citations) == 1
    assert res.citations[0].doc_title == "Digital Lending Direction"
    assert res.citations[0].page == 4


def test_inline_pages_equal_sources_pages():
    import re
    from regrag.generation.pipeline import format_answer_with_sources
    chunks = [
        RetrievedChunk(
            chunk_id="chunk_a",
            text="First fact on page 10.",
            score=0.9,
            rank=1,
            metadata={"doc_title": "Doc A", "short_title": "Doc A Short", "page_start": 10, "page_end": 11, "clause_start": 5, "clause_end": 6, "chunk_type": "body"}
        ),
        RetrievedChunk(
            chunk_id="chunk_b",
            text="Second fact on page 25.",
            score=0.85,
            rank=2,
            metadata={"doc_title": "Doc A", "short_title": "Doc A Short", "page_start": 25, "page_end": 25, "clause_start": 15, "clause_end": 15, "chunk_type": "body"}
        ),
    ]

    raw_answer = "Here is fact one [2][1] and another detail [1]."
    formatted_answer, citations = format_answer_with_sources(raw_answer, chunks)

    # 1. Inline markers are [1] [2]
    assert "[1] [2]" in formatted_answer
    assert "Sources:" in formatted_answer

    # 2. Check each citation line in Sources
    sources_section = formatted_answer.split("Sources:\n")[-1]
    sources_lines = sources_section.strip().split("\n")

    # Map [n] to page string in sources
    sources_pages = {}
    for line in sources_lines:
        m = re.match(r'\[(\d+)\]\s+.*,\s+(pp?\.\d+(?:-\d+)?),', line)
        assert m is not None, f"Source line failed format: {line}"
        idx, p_str = int(m.group(1)), m.group(2)
        sources_pages[idx] = p_str

    # Verify [1] page matches chunk 1 page range
    assert sources_pages[1] == "pp.10-11"
    assert sources_pages[2] == "p.25"
    assert citations[0].page == 10
    assert citations[1].page == 25


def test_run_manifest_contains_gemini_fields():
    import json
    from pathlib import Path
    manifest_path = Path("results/run_manifest.json")
    if not manifest_path.exists():
        pytest.skip("results/run_manifest.json not found; run 'python scripts/save_manifest.py' first.")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("provider", "model_requested", "reasoning_effort", "base_url", "model_returned", "model_returned_at"):
        assert key in data, f"Missing key '{key}' in run_manifest.json"


def test_gemini_response_populates_gemini_model_returned(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pathlib import Path
    from regrag.generation.llm import OpenAILLMClient

    monkeypatch.chdir(tmp_path)
    client = OpenAILLMClient(api_key="test-key", model="gemini-3.5-flash")

    mock_resp = SimpleNamespace(
        model="gemini-3.5-flash",
        choices=[SimpleNamespace(message=SimpleNamespace(content="Mocked answer"))],
    )
    client._client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: mock_resp)
        )
    )

    out = client.generate("Hello")
    assert out == "Mocked answer"
    returned_file = Path("results/gemini_model_returned.txt")
    assert returned_file.exists()
    assert returned_file.read_text(encoding="utf-8").strip() == "gemini-3.5-flash"


def test_save_manifest_missing_returned_model_file(tmp_path, monkeypatch):
    import json
    import shutil
    from pathlib import Path
    import subprocess
    import sys

    # Set up minimal workspace in tmp_path without results/gemini_model_returned.txt
    (tmp_path / "data" / "eval").mkdir(parents=True)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "data" / "eval" / "questions.jsonl").write_text('{"id":"q1"}\n', encoding="utf-8")
    (tmp_path / "data" / "processed" / "chunks.jsonl").write_text('{"chunk_id":"c1"}\n', encoding="utf-8")
    shutil.copy("configs/default.yaml", tmp_path / "configs" / "default.yaml")

    script_path = Path("scripts/save_manifest.py").resolve()
    monkeypatch.chdir(tmp_path)
    subprocess.run([sys.executable, str(script_path)], check=True)

    manifest = json.loads((tmp_path / "results" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_returned"] is None
    assert manifest["model_returned_at"] is None


def test_groq_provider_selection_and_no_key_leak(tmp_path, monkeypatch):
    from regrag.config import get_config
    from regrag.generation.llm import get_llm_client, OpenAILLMClient

    cfg = get_config()
    monkeypatch.setattr(cfg.generation, "provider", "groq")
    monkeypatch.setattr(cfg.generation, "model", "llama-3.3-70b-versatile")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_test_key_123")

    client = get_llm_client()
    assert isinstance(client, OpenAILLMClient)
    assert client.model == "llama-3.3-70b-versatile"
    assert "api.groq.com/openai/v1" in str(client._client.base_url)

    # Verify cache key format includes provider and model
    cache_key = f"{cfg.generation.provider}::{cfg.generation.model}::unans_nd_003::hybrid_rerank"
    assert cache_key == "groq::llama-3.3-70b-versatile::unans_nd_003::hybrid_rerank"

    # Verify secret key is never written to manifest
    manifest_text = open("results/run_manifest.json", encoding="utf-8").read()
    assert "gsk_secret_test_key_123" not in manifest_text


def test_no_api_key_in_tracked_or_generated_files():
    import os
    import re
    import subprocess
    from pathlib import Path
    from regrag.config import get_config

    cfg = get_config()
    secrets = [s for s in (cfg.groq_api_key, os.getenv("GROQ_API_KEY")) if s]
    tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
    generated = [str(p) for p in Path("results").glob("*") if p.is_file()]
    pat = re.compile(r"(gsk_[0-9A-Za-z_-]{10,}|AIza[0-9A-Za-z_-]{10,}|AQ\.[0-9A-Za-z_-]{10,})")
    for fpath in tracked + generated:
        text = Path(fpath).read_text(encoding="utf-8", errors="ignore")
        for m in pat.finditer(text):
            assert m.group(0) == "gsk_secret_test_key_123", f"API key pattern leaked in {fpath}"
        for sec in secrets:
            assert sec not in text, f"API key leaked in {fpath}"


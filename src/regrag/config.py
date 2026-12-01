from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ChunkingConfig(BaseModel):
    size_tokens: int = 512
    overlap_tokens: int = 64
    overlap_sentences: int = 1
    exclude_annex: bool = False


class EmbeddingConfig(BaseModel):
    model: str = "BAAI/bge-small-en-v1.5"
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    batch_size: int = 32


class RetrievalConfig(BaseModel):
    mode: str = "vector"  # vector | bm25 | hybrid | hybrid_rerank
    top_k: int = 5
    candidate_pool: int = 30
    rrf_k: int = 60


class RerankerConfig(BaseModel):
    model: str = "BAAI/bge-reranker-base"


class GenerationConfig(BaseModel):
    provider: str = "openai"  # openai | anthropic | ollama | gemini | groq
    model: str = "gpt-4o-mini"
    base_url: Optional[str] = None
    temperature: float = 0.1
    max_tokens: int = 1024
    reasoning_effort: Optional[str] = "low"
    short_title: bool = False


class AbstentionConfig(BaseModel):
    enabled: bool = True
    min_score: float = 0.55
    thresholds: Dict[str, float] = Field(
        default_factory=lambda: {
            "vector": 0.55,
            "bm25": 10.0,
            "hybrid": 0.015,
            "hybrid_rerank": 0.0,
        }
    )


class PathsConfig(BaseModel):
    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    chunks_file: Path = Path("data/processed/chunks.jsonl")
    chroma_db_dir: Path = Path("chroma_db")
    bm25_index_dir: Path = Path("data/bm25_index")
    eval_dir: Path = Path("data/eval")


class AppConfig(BaseSettings):
    """RegRAG application settings loaded from YAML and overridden by environment variables."""

    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    abstention: AbstentionConfig = Field(default_factory=AbstentionConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

    # Secrets and environment overrides from .env
    gemini_api_key: Optional[str] = None
    groq_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    llm_provider: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @classmethod
    def load_from_yaml(cls, yaml_path: str | Path = "configs/default.yaml") -> "AppConfig":
        """Load configuration from a YAML file, with .env and environment variable overrides."""
        path = Path(yaml_path)
        data: Dict[str, Any] = {}
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
                if loaded:
                    data = loaded

        # Create settings instance (BaseSettings merges data and env vars)
        instance = cls(**data)

        # Allow environment overrides for generator provider/model if specified
        if instance.llm_provider:
            instance.generation.provider = instance.llm_provider
        if instance.llm_model:
            instance.generation.model = instance.llm_model

        return instance


# Global cached configuration instance helper
_DEFAULT_CONFIG: Optional[AppConfig] = None


def get_config(yaml_path: str | Path = "configs/default.yaml") -> AppConfig:
    """Return an AppConfig instance from the specified YAML file."""
    global _DEFAULT_CONFIG
    if _DEFAULT_CONFIG is None or yaml_path != "configs/default.yaml":
        config = AppConfig.load_from_yaml(yaml_path)
        if yaml_path == "configs/default.yaml":
            _DEFAULT_CONFIG = config
        return config
    return _DEFAULT_CONFIG

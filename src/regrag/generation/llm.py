from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Optional
from regrag.config import get_config


class LLMClient(ABC):
    """Abstract base class for provider-agnostic LLM completion clients."""

    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate text completion for prompt."""
        ...


class OpenAILLMClient(LLMClient):
    """OpenAI API client (and compatible endpoints like Gemini or local Ollama)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ):
        config = get_config()
        self.api_key = api_key or config.openai_api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or config.generation.model
        self.base_url = base_url or config.llm_base_url or os.getenv("LLM_BASE_URL")
        self.temperature = (
            temperature if temperature is not None else config.generation.temperature
        )
        self.max_tokens = max_tokens or config.generation.max_tokens
        self.reasoning_effort = reasoning_effort or config.generation.reasoning_effort

        try:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.api_key or "sk-dummy-key",
                base_url=self.base_url if self.base_url else None,
            )
        except ImportError:
            self._client = None

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        if self._client is None:
            raise RuntimeError("The openai package is required for OpenAILLMClient.")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Retry with exponential backoff on 429/503/rate limits
        import time
        max_retries = 5
        base_delay = 1.0

        extra_kwargs = {}
        # Support reasoning_effort if model supports it (and not using pure v1 chat endpoints that reject it)
        if self.reasoning_effort and "flash" not in self.model.lower():
            extra_kwargs["reasoning_effort"] = self.reasoning_effort

        for attempt in range(max_retries):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    **extra_kwargs,
                )
                returned_model = getattr(response, "model", None)
                if returned_model:
                    from pathlib import Path
                    for fname in ("results/gemini_model_returned.txt", "results/model_returned.txt"):
                        out_file = Path(fname)
                        out_file.parent.mkdir(parents=True, exist_ok=True)
                        out_file.write_text(str(returned_model), encoding="utf-8")
                return response.choices[0].message.content or ""
            except Exception as e:
                err_str = str(e).lower()
                is_rate_limit_or_unavailable = (
                    "429" in err_str or "rate limit" in err_str or "503" in err_str or "unavailable" in err_str
                )
                if is_rate_limit_or_unavailable and attempt < max_retries - 1:
                    sleep_time = base_delay * (2 ** attempt)
                    time.sleep(sleep_time)
                    continue
                raise RuntimeError(f"OpenAI completion error: {e}") from e


class AnthropicLLMClient(LLMClient):
    """Anthropic Claude API client."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        config = get_config()
        self.api_key = api_key or config.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model or "claude-3-5-sonnet-20241022"
        self.temperature = (
            temperature if temperature is not None else config.generation.temperature
        )
        self.max_tokens = max_tokens or config.generation.max_tokens

        try:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self.api_key or "dummy")
        except ImportError:
            self._client = None

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        if self._client is None:
            raise RuntimeError("The anthropic package is required for AnthropicLLMClient.")

        try:
            response = self._client.messages.create(
                model=self.model,
                system=system_prompt or "",
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.content[0].text
        except Exception as e:
            raise RuntimeError(f"Anthropic completion error: {e}") from e


def get_llm_client(provider: Optional[str] = None) -> LLMClient:
    """Factory to instantiate the configured LLM client."""
    config = get_config()
    chosen_provider = (provider or config.generation.provider or "openai").lower()

    if chosen_provider == "openai":
        return OpenAILLMClient()
    elif chosen_provider == "anthropic":
        return AnthropicLLMClient()
    elif chosen_provider == "gemini":
        # Gemini provides an OpenAI-compatible endpoint
        api_key = config.gemini_api_key or os.getenv("GEMINI_API_KEY")
        base_url = config.llm_base_url or os.getenv("LLM_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta/openai/"
        model = config.generation.model or os.getenv("LLM_MODEL") or "gemini-1.5-flash"
        return OpenAILLMClient(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
    elif chosen_provider == "groq":
        api_key = config.groq_api_key or os.getenv("GROQ_API_KEY")
        base_url = config.generation.base_url or "https://api.groq.com/openai/v1"
        model = config.generation.model or os.getenv("LLM_MODEL")
        return OpenAILLMClient(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
    elif chosen_provider == "ollama":
        # Ollama supports the OpenAI-compatible chat API
        return OpenAILLMClient(
            base_url=config.llm_base_url or "http://localhost:11434/v1",
            model=config.generation.model or "llama3",
            api_key="ollama",
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {chosen_provider}")

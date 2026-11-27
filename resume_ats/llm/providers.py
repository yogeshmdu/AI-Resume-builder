"""Multi-provider async LLM clients (Gemini, OpenAI, Anthropic, Ollama, Offline)."""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from typing import Any
from resume_ats.config import Settings, get_settings
from resume_ats.llm.base import LLMProvider


async def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """POST JSON using httpx if available, otherwise stdlib urllib in a worker thread."""
    req_headers = {
        "Content-Type": "application/json",
        "User-Agent": "ResumeForge-ATS/1.0",
        **(headers or {}),
    }
    try:
        import httpx  # type: ignore

        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, json=payload, headers=req_headers)
            resp.raise_for_status()
            return resp.json()
    except ImportError:
        def _sync_post() -> dict[str, Any]:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))

        return await asyncio.to_thread(_sync_post)


class GeminiProvider(LLMProvider):
    provider_name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash", timeout: float = 45.0) -> None:
        self.api_key = api_key
        self.model_name = model or "gemini-2.5-flash"
        self.timeout = timeout

    async def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.25) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        headers = {"x-goog-api-key": self.api_key}
        data = await _post_json(url, payload, headers=headers, timeout=self.timeout)
        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()


class OpenAIProvider(LLMProvider):
    provider_name = "openai"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout: float = 45.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_name = model or "gpt-4o-mini"
        self.timeout = timeout

    async def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.25) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model_name,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = await _post_json(url, payload, headers=headers, timeout=self.timeout)
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"OpenAI-compatible endpoint returned no choices: {data}")
        return (choices[0].get("message", {}).get("content") or "").strip()


class AnthropicProvider(LLMProvider):
    provider_name = "anthropic"

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-20250514",
        timeout: float = 45.0,
    ) -> None:
        self.api_key = api_key
        self.model_name = model or "claude-sonnet-4-20250514"
        self.timeout = timeout

    async def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.25) -> str:
        url = "https://api.anthropic.com/v1/messages"
        payload = {
            "model": self.model_name,
            "max_tokens": 2500,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        data = await _post_json(url, payload, headers=headers, timeout=self.timeout)
        blocks = data.get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()


class OllamaProvider(LLMProvider):
    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.1",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model or "llama3.1"
        self.timeout = timeout

    async def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.25) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = await _post_json(url, payload, timeout=self.timeout)
        return data.get("message", {}).get("content", "").strip()


class HeuristicOfflineProvider(LLMProvider):
    """Deterministic NLP fallback provider — enables zero-key offline execution."""

    provider_name = "offline"
    model_name = "deterministic-nlp-v1"

    async def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.25) -> str:
        return user_prompt

    async def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        # Workflows inspect provider_name == "offline" to invoke structured NLP builders directly.
        return {"mode": "offline"}


def list_available_providers(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Report all supported LLM backends and whether credentials are configured."""
    cfg = settings or get_settings()
    return [
        {
            "id": "offline",
            "name": "Deterministic NLP Engine (Zero-Key Local)",
            "configured": True,
            "default_model": "deterministic-nlp-v1",
        },
        {
            "id": "gemini",
            "name": "Google Gemini API",
            "configured": bool(cfg.gemini_api_key),
            "default_model": cfg.llm_model or "gemini-2.5-flash",
        },
        {
            "id": "openai",
            "name": "OpenAI / OpenAI-Compatible API",
            "configured": bool(cfg.openai_api_key),
            "default_model": cfg.llm_model or "gpt-4o-mini",
        },
        {
            "id": "anthropic",
            "name": "Anthropic Claude API",
            "configured": bool(cfg.anthropic_api_key),
            "default_model": cfg.llm_model or "claude-sonnet-4-20250514",
        },
        {
            "id": "ollama",
            "name": "Ollama Local LLM",
            "configured": True,
            "default_model": cfg.llm_model or "llama3.1",
            "base_url": cfg.ollama_base_url,
        },
    ]


def create_llm_provider(
    provider_override: str | None = None,
    model_override: str | None = None,
    api_key_override: str | None = None,
    settings: Settings | None = None,
) -> LLMProvider:
    """Instantiate the selected or auto-detected LLM provider."""
    cfg = settings or get_settings()
    chosen = (provider_override or cfg.llm_provider or "auto").strip().lower()
    model = (model_override or cfg.llm_model or "").strip()

    if chosen == "auto":
        if cfg.gemini_api_key:
            chosen = "gemini"
        elif cfg.openai_api_key:
            chosen = "openai"
        elif cfg.anthropic_api_key:
            chosen = "anthropic"
        else:
            chosen = "offline"

    if chosen == "gemini":
        key = api_key_override or cfg.gemini_api_key
        if not key:
            return HeuristicOfflineProvider()
        return GeminiProvider(api_key=key, model=model or "gemini-2.5-flash", timeout=cfg.llm_timeout_seconds)

    if chosen == "openai":
        key = api_key_override or cfg.openai_api_key
        if not key:
            return HeuristicOfflineProvider()
        return OpenAIProvider(
            api_key=key,
            base_url=cfg.openai_base_url,
            model=model or "gpt-4o-mini",
            timeout=cfg.llm_timeout_seconds,
        )

    if chosen == "anthropic":
        key = api_key_override or cfg.anthropic_api_key
        if not key:
            return HeuristicOfflineProvider()
        return AnthropicProvider(
            api_key=key,
            model=model or "claude-sonnet-4-20250514",
            timeout=cfg.llm_timeout_seconds,
        )

    if chosen == "ollama":
        return OllamaProvider(
            base_url=cfg.ollama_base_url,
            model=model or "llama3.1",
            timeout=max(60.0, cfg.llm_timeout_seconds),
        )

    return HeuristicOfflineProvider()

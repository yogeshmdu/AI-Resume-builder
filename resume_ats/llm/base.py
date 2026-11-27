"""Base LLM provider abstraction and robust JSON extraction utilities."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an LLM response, handling code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL | re.I)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            cleaned = candidate

    decoder = json.JSONDecoder()
    idx = 0
    while True:
        brace = cleaned.find("{", idx)
        if brace == -1:
            break
        try:
            obj, _ = decoder.raw_decode(cleaned, brace)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = brace + 1
    return json.loads(cleaned)


class LLMProvider(ABC):
    """Unified async interface for cloud, local, and offline heuristic LLM backends."""

    provider_name: str = "base"
    model_name: str = "unknown"

    @abstractmethod
    async def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.25) -> str:
        """Generate plain text or markdown from prompts."""

    async def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        """Generate and parse a JSON object from the provider."""
        strict_system = (
            f"{system_prompt}\n\n"
            "CRITICAL: Respond ONLY with a single valid JSON object. "
            "Do not include markdown commentary outside JSON."
        )
        raw = await self.generate_text(strict_system, user_prompt, temperature=temperature)
        return extract_json_object(raw)

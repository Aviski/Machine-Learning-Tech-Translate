"""Async OpenAI-compatible LLM client for VT ARC (and compatible endpoints)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml
from dotenv import load_dotenv


class LLMClientError(RuntimeError):
    """Raised when the LLM API cannot be reached or returns an error."""


@dataclass
class LLMSettings:
    """Connection and generation settings for the OpenAI-compatible LLM API."""

    base_url: str
    api_key: str
    default_model: str
    temperature: float = 0.2
    max_tokens: int = 1500
    timeout_seconds: float = 60.0


def load_llm_settings(
    *,
    rewrite_config_path: Path = Path("configs/llm_rewrite.yaml"),
    env_path: Path = Path(".env"),
) -> LLMSettings:
    """Load LLM endpoint config, generation defaults, and API_KEY from .env."""
    if env_path.exists():
        load_dotenv(env_path, override=False)

    rewrite_cfg: dict[str, Any] = {}
    if rewrite_config_path.exists():
        rewrite_cfg = (
            yaml.safe_load(rewrite_config_path.read_text(encoding="utf-8")) or {}
        ).get("llm", {})

    base_url = str(
        os.getenv("LLM_BASE_URL")
        or rewrite_cfg.get("base_url")
        or "https://llm-api.arc.vt.edu/api/v1/"
    ).rstrip("/")

    api_key = str(
        os.getenv("API_KEY")
    ).strip()

    default_model = str(
        os.getenv("LLM_MODEL_NAME")
        or rewrite_cfg.get("model_name")
        or "gpt-oss-120b"
    ).strip()

    temperature = float(rewrite_cfg.get("temperature", 0.2))
    max_tokens = int(rewrite_cfg.get("max_tokens", 1500))
    timeout_ms = float(rewrite_cfg.get("timeout_ms", 60000))
    timeout_seconds = max(timeout_ms / 1000.0, 10.0)

    return LLMSettings(
        base_url=base_url,
        api_key=api_key,
        default_model=default_model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
    )


class OpenAICompatibleLLMClient:
    """Minimal async client for OpenAI-compatible /chat/completions endpoints."""

    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings

    @property
    def is_configured(self) -> bool:
        return bool(self.settings.api_key)

    async def complete(
        self,
        prompt: str,
        *,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send a single user prompt to /chat/completions and return assistant text."""
        if not self.settings.api_key:
            raise LLMClientError(
                "No LLM API key configured. Set API_KEY in .env (or enable Dry-Run mode to preview scores and prompts)."
            )

        url = f"{self.settings.base_url}/chat/completions"
        payload = {
            "model": (model_name or self.settings.default_model).strip(),
            "messages": [
                {
                    "role": "system",
                    "content": "You are TechTranslate, a precise and clear technical communicator.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.settings.temperature if temperature is None else temperature,
            "max_tokens": self.settings.max_tokens if max_tokens is None else max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
        }

        try:
            async with httpx.AsyncClient(timeout=self.settings.timeout_seconds) as client:
                response = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise LLMClientError(
                f"Timed out waiting for LLM API at {url} after {self.settings.timeout_seconds:.0f}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMClientError(f"Failed to reach LLM API at {url}: {exc}") from exc

        if response.status_code >= 400:
            detail = response.text[:400].strip()
            raise LLMClientError(
                f"LLM API returned HTTP {response.status_code}: {detail}"
            )

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMClientError(f"Unexpected LLM API response format: {response.text[:300]}") from exc

        return str(content).strip()

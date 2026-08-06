"""DeepSeek chat-completions client (OpenAI-compatible API)."""

# ruff: noqa: ANN401, EM101, EM102, PLR0913, TRY003

from __future__ import annotations

import logging
from typing import Any

import httpx

from ..config.settings import Settings
from ..config.settings import settings as default_settings
from .base import BaseLLMClient

logger = logging.getLogger(__name__)

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
_PLACEHOLDER_KEYS = {"", "sk-...", "changeme", "your-api-key"}


class DeepSeekClient(BaseLLMClient):
    """Async client for DeepSeek's OpenAI-compatible chat API."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = DEFAULT_DEEPSEEK_BASE_URL,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        timeout_seconds: float = 120.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, api_key=api_key, base_url=base_url, **kwargs)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._client: httpx.AsyncClient | None = None

    @classmethod
    def from_settings(cls, settings_obj: Settings | None = None) -> DeepSeekClient:
        """Build a client from application settings.

        DeepSeek's default base URL is used when none is configured, and the
        provider-specific model is used when the caller still has the old
        generic ``gpt-4o`` default but has selected DeepSeek.
        """
        conf = settings_obj or default_settings
        base_url = (conf.llm_base_url or "").strip() or DEFAULT_DEEPSEEK_BASE_URL
        model = conf.llm_model
        if conf.llm_provider.lower() == "deepseek" and model == "gpt-4o":
            model = DEFAULT_DEEPSEEK_MODEL
        return cls(
            model=model,
            api_key=conf.llm_api_key,
            base_url=base_url,
            temperature=conf.llm_temperature,
            max_tokens=conf.llm_max_tokens,
        )

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send a chat-completions request and return the model text."""
        self._require_api_key()
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        client = await self._get_client()
        try:
            response = await client.post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            logger.exception(
                "DeepSeek API error %s: %s",
                exc.response.status_code,
                exc.response.text[:500],
            )
            raise

        data = response.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected DeepSeek response: {data!r}") from exc

    def _require_api_key(self) -> None:
        key = (self.api_key or "").strip()
        if not key or key in _PLACEHOLDER_KEYS:
            raise ValueError(
                "DeepSeek API key is not configured. Set AAIP_LLM_API_KEY in .env."
            )

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout_seconds)
            )
        return self._client

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

"""LLM client scaffolding."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

from ..application.ports import LLMPort


@dataclass
class LLMResponse:
    """Structured LLM output."""
    content: str
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseLLMClient(LLMPort):
    """Abstract LLM client that all providers must implement."""

    def __init__(self, model: str, api_key: str, base_url: str = "", **kwargs: Any) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self._extra_kwargs = kwargs

    @abc.abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        ...

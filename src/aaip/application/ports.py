"""Port interfaces for the outer infrastructure layers."""

# ruff: noqa: ANN401

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ConnectorPort(ABC):
    """Interface for fetching raw data from an external source."""

    @abstractmethod
    async def fetch(self, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Pull data from the external source."""
        ...

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Human-readable name of the data source."""
        ...


class PipelinePort(ABC):
    """Interface for a processing pipeline stage."""

    @abstractmethod
    async def run(self, data: Any, context: dict[str, Any] | None = None) -> Any:
        """Execute this pipeline stage."""
        ...


class LLMPort(ABC):
    """Interface for LLM text generation."""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send a prompt to the LLM and return the response."""
        ...

"""Abstract base for all data-source connectors."""

from __future__ import annotations

import abc
from typing import Any

from ..application.ports import ConnectorPort
from ..domain.models import DataSourceType


class BaseConnector(ConnectorPort):
    """Shared scaffolding for connector implementations.

    Subclasses must implement ``fetch()`` and set ``source_type``.
    """

    source_type: DataSourceType
    name: str

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}

    @property
    def source_name(self) -> str:
        return self.name

    @abc.abstractmethod
    async def fetch(self, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        ...

    async def validate(self) -> bool:
        """Returns ``True`` if the connector can reach its source."""
        return True

"""Central registry for discovering and managing connectors."""

from __future__ import annotations

from typing import Any

from .base import BaseConnector


class ConnectorRegistry:
    """Singleton-style registry of available data-source connectors.

    New connectors self-register via ``register()`` so the platform
    can discover them without hard-coded imports.
    """

    _connectors: dict[str, type[BaseConnector]] = {}

    @classmethod
    def register(cls, connector_cls: type[BaseConnector]) -> type[BaseConnector]:
        """Decorator: register a connector class by its source name."""
        name = getattr(connector_cls, "name", connector_cls.__name__)
        cls._connectors[name] = connector_cls
        return connector_cls

    @classmethod
    def get(cls, name: str) -> type[BaseConnector] | None:
        return cls._connectors.get(name)

    @classmethod
    def list(cls) -> dict[str, type[BaseConnector]]:
        return dict(cls._connectors)

    @classmethod
    def instantiate(cls, name: str, config: dict[str, Any] | None = None) -> BaseConnector | None:
        klass = cls.get(name)
        if klass is None:
            return None
        return klass(config=config or {})

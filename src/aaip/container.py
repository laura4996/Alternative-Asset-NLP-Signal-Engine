"""Dependency-Injection container wiring the application graph."""

from __future__ import annotations

from dependency_injector import containers, providers

from .pipeline.factory import build_document_pipeline


class Container(containers.DeclarativeContainer):
    """Top-level DI container for AAIP.

    Wiring is intentionally sparse — concrete implementations
    will be added as each module is built out.
    """

    wiring_config = containers.WiringConfiguration(
        modules=[
            ".interfaces.api",
        ],
    )

    document_pipeline = providers.Factory(build_document_pipeline)

    # ── Lifecycle hooks ──────────────────────────────────

    def init_resources(self) -> None:
        """Initialize long-lived resources (e.g. DB pool, LLM client)."""

    async def shutdown_resources(self) -> None:
        """Gracefully tear down resources."""

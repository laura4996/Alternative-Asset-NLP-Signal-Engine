"""Shared test fixtures for the AAIP test suite."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

import pytest
import pytest_asyncio


@pytest.fixture(scope="session")
def event_loop():
    """Session-scoped event loop for async tests."""
    import asyncio

    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def sample_asset_data() -> dict[str, Any]:
    return {
        "name": "Test Fund",
        "asset_class": "private_equity",
        "description": "A test asset for development.",
    }


@pytest_asyncio.fixture
async def async_client() -> AsyncGenerator[Any, None]:
    """Provide an ``httpx.AsyncClient`` pointed at the test app.

    Override in your test module by importing the FastAPI ``app``
    and using ``TestClient`` or ``httpx.AsyncClient(app=app)``.
    """
    from httpx import AsyncClient, ASGITransport
    from aaip.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

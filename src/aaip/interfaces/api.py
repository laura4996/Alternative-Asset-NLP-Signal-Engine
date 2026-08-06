"""Top-level FastAPI router aggregating all sub-routers."""

from __future__ import annotations

from fastapi import APIRouter

from .connectors_router import router as connectors_router

router = APIRouter()


@router.get("/ping", tags=["system"])
async def ping() -> dict[str, str]:
    """Liveness check."""
    return {"ping": "pong"}


router.include_router(connectors_router)
"""Future routers will be added here as modules are built out:
- connectors_router
- pipeline_router
- llm_router
"""

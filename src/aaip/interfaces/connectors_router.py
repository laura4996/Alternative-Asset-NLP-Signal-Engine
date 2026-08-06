"""FastAPI router exposing connector endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from ..connectors import ConnectorRegistry

router = APIRouter(prefix="/connectors", tags=["connectors"])


# ── RSS ──────────────────────────────────────────────────────────────────


@router.get("/rss/sources")
async def list_rss_sources():
    """List configured RSS feed sources."""
    connector_cls = ConnectorRegistry.get("rss")
    if connector_cls is None:
        raise HTTPException(status_code=500, detail="RSS connector not registered")
    connector = connector_cls()
    feeds = connector.load_sources()
    return {"sources": feeds}


@router.get("/rss/news")
async def get_rss_news(
    limit_per_feed: int = Query(20, ge=1, le=100),
    reset_dedup: bool = Query(False),
):
    """Fetch news from configured RSS feeds (chinanews by default)."""
    connector_cls = ConnectorRegistry.get("rss")
    if connector_cls is None:
        raise HTTPException(status_code=500, detail="RSS connector not registered")

    connector = connector_cls()
    params: dict[str, Any] = {
        "limit_per_feed": limit_per_feed,
        "reset_dedup": reset_dedup,
    }
    try:
        documents = await connector.fetch(params)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch RSS: {exc}")
    return {
        "count": len(documents),
        "documents": [doc.model_dump(mode="json") for doc in documents],
    }


# ── Yahoo Finance ────────────────────────────────────────────────────────


@router.get("/yfinance/news")
async def get_yfinance_news(
    symbol: str = Query("finance", description="Ticker symbol"),
    limit: int = Query(10, ge=1, le=50),
):
    """Fetch news via Yahoo Finance (free, no API key)."""
    connector_cls = ConnectorRegistry.get("yfinance")
    if connector_cls is None:
        raise HTTPException(status_code=500, detail="YFinance connector not registered")

    connector = connector_cls()
    try:
        documents = await connector.fetch({"symbol": symbol, "limit": limit})
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch news: {exc}")
    finally:
        await connector.close()
    return {
        "count": len(documents),
        "symbol": symbol,
        "documents": [doc.model_dump(mode="json") for doc in documents],
    }


# ── Default ──────────────────────────────────────────────────────────────


@router.get("/news")
async def get_news(
    symbol: str = Query("finance", description="Ticker symbol"),
    limit: int = Query(10, ge=1, le=50),
):
    """Fetch news via the best available free connector."""
    connector_cls = ConnectorRegistry.get("yfinance")
    if connector_cls is None:
        raise HTTPException(status_code=500, detail="No news connector available")
    connector = connector_cls()
    try:
        documents = await connector.fetch({"symbol": symbol, "limit": limit})
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch news: {exc}")
    finally:
        await connector.close()
    return {
        "count": len(documents),
        "symbol": symbol,
        "documents": [doc.model_dump(mode="json") for doc in documents],
    }


# ── Registry ─────────────────────────────────────────────────────────────


@router.get("/registry")
async def list_connectors():
    """List all registered connectors."""
    return {"connectors": list(ConnectorRegistry.list().keys())}

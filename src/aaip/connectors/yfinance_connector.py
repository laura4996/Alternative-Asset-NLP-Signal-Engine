"""Yahoo Finance connector (direct HTTP API).

Fetches stock-related news via Yahoo Finance's free search endpoint.
Does not require any API key.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Any

import httpx

from ..domain.models import DataSourceType, Document
from .base import BaseConnector
from .registry import ConnectorRegistry

logger = logging.getLogger(__name__)

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)

# Extracts the meta description / og:description from an article page.
_META_DESC_RE = re.compile(
    r'<meta[^>]+(?:name|property)="?(?:description|og:description|twitter:description)"?[^>]+'
    r'content="([^"]+)"',
    re.IGNORECASE,
)


@ConnectorRegistry.register
class YFinanceConnector(BaseConnector):
    """Connector that fetches financial news via Yahoo Finance's public API.

    No API key needed - works out of the box.
    The search endpoint does not include article text, so the connector
    optionally fetches each article page and extracts its meta
    description as the document ``content``.
    """

    name = "yfinance"
    source_type = DataSourceType.API

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self._client: httpx.AsyncClient | None = None
        self._fetch_content: bool = bool((config or {}).get("fetch_content", True))

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                headers={"User-Agent": _USER_AGENT},
                timeout=httpx.Timeout(15.0),
                follow_redirects=True,
            )
        return self._client

    async def fetch(self, params: dict[str, Any] | None = None) -> list[Document]:
        """Fetch news from Yahoo Finance.

        Parameters
        ----------
        params : dict, optional
            - ``symbol`` : str - ticker (e.g. AAPL). If omitted, uses "finance".
            - ``limit`` : int - max articles (default 10, max 50).
            - ``fetch_content`` : bool - fetch article summaries (default True).
        """
        p = params or {}
        symbol: str = p.get("symbol") or "finance"
        limit: int = min(int(p.get("limit", 10)), 50)
        fetch_content: bool = bool(p.get("fetch_content", self._fetch_content))

        client = await self._get_client()
        url = "https://query1.finance.yahoo.com/v1/finance/search"

        try:
            resp = await client.get(url, params={"q": symbol, "newsCount": limit})
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.error("Yahoo Finance API error for %s: %s", symbol, exc)
            return []

        raw_articles = data.get("news", [])
        docs = self._to_documents(raw_articles, symbol)

        if fetch_content:
            await self._enrich_content(docs)

        return docs

    async def validate(self) -> bool:
        """Check that Yahoo Finance is reachable."""
        try:
            client = await self._get_client()
            resp = await client.get(
                "https://query1.finance.yahoo.com/v1/finance/search",
                params={"q": "test", "newsCount": 1},
            )
            return resp.is_success
        except Exception:
            return False

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    # -- Content enrichment --------------------------------------------

    async def _enrich_content(self, docs: list[Document]) -> None:
        """Fetch each article's meta description and fill ``content``."""
        if not docs:
            return

        semaphore = asyncio.Semaphore(5)

        async def _enrich(doc: Document) -> None:
            if not doc.url:
                return
            async with semaphore:
                summary = await self._fetch_article_summary(doc.url)
            if summary:
                doc.content = summary

        await asyncio.gather(*(_enrich(d) for d in docs))

    async def _fetch_article_summary(self, url: str) -> str:
        """Fetch a Yahoo article page and extract its meta description."""
        try:
            client = await self._get_client()
            resp = await client.get(url)
            resp.raise_for_status()
            match = _META_DESC_RE.search(resp.text)
            if match:
                return match.group(1).strip()
        except Exception as exc:
            logger.warning("Failed to fetch article summary %s: %s", url, exc)
        return ""

    # -- Document conversion --------------------------------------------

    @staticmethod
    def _to_documents(articles: list[dict[str, Any]], symbol: str) -> list[Document]:
        docs: list[Document] = []
        for item in articles:
            published = item.get("providerPublishTime")
            if isinstance(published, (int, float)):
                published_dt = datetime.fromtimestamp(published, tz=timezone.utc)
            else:
                published_dt = None

            related = item.get("relatedTickers") or []

            doc = Document(
                source=f"yfinance:{symbol}",
                source_type="news",
                title=item.get("title", ""),
                content="",
                url=item.get("link", ""),
                author=item.get("publisher", ""),
                published_at=published_dt,
                language="en",
                metadata={
                    "symbol": symbol,
                    "type": item.get("type", ""),
                    "related_tickers": related,
                },
                raw=item,
            )
            docs.append(doc)

        return docs

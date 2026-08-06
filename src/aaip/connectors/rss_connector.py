"""RSS feed connector using feedparser.

Loads feed URLs from ``rss_sources.yaml``, parses each feed,
and returns standardized ``Document`` objects with built-in
deduplication, retry, and timeout handling.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import feedparser
import yaml

from ..domain.models import DataSourceType, Document
from .base import BaseConnector
from .registry import ConnectorRegistry

logger = logging.getLogger(__name__)

async def _fetch_with_retry(
    url: str,
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            raw = await asyncio.get_event_loop().run_in_executor(
                None, lambda u=url: feedparser.parse(u))
            if raw.bozo and not raw.entries:
                raise ValueError(str(raw.bozo_exception or "Malformed feed"))
            return raw
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                delay = base_delay * (2.0 ** (attempt - 1))
                logger.warning("RSS retry %d/%d for %s after %.1fs: %s", attempt, max_retries, url, delay, exc)
                await asyncio.sleep(delay)
    raise RuntimeError(f"All {max_retries} retries exhausted for {url}") from last_exc


@ConnectorRegistry.register
class RSSConnector(BaseConnector):
    """Connector that fetches and parses RSS/Atom feeds.

    Feed URLs are loaded from ``rss_sources.yaml``.  New feeds can
    be added to the YAML file without changing code.
    Duplicate detection uses an in-memory set of seen URLs.
    """

    name = "rss"
    source_type = DataSourceType.RSS

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self._seen_urls: set[str] = set()

    def load_sources(self, yaml_path: str | Path | None = None) -> list[dict[str, Any]]:
        if yaml_path is None:
            yaml_path = Path(__file__).resolve().parent.parent / "config" / "rss_sources.yaml"
        path = Path(yaml_path)
        if not path.exists():
            logger.warning("RSS config not found at %s", path)
            return []
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        sources = (data or {}).get("sources", [])
        enabled = [s for s in sources if s.get("enabled", True)]
        logger.info("Loaded %d RSS feed(s) from %s", len(enabled), path)
        return enabled

    async def fetch(self, params: dict[str, Any] | None = None) -> list[Document]:
        p = params or {}
        limit_per_feed = int(p.get("limit_per_feed", 20))
        yaml_path = p.get("yaml_path")
        if p.get("reset_dedup"):
            self._seen_urls.clear()
        feeds = self.load_sources(yaml_path)
        if not feeds:
            return []
        tasks = [self._fetch_one(feed, limit_per_feed) for feed in feeds]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        docs: list[Document] = []
        for feed, result in zip(feeds, results):
            if isinstance(result, Exception):
                logger.error("Failed RSS feed %s: %s", feed.get("name"), result)
                continue
            docs.extend(result)
        logger.info("RSS done: %d docs from %d feeds", len(docs), len(feeds))
        return docs

    async def validate(self) -> bool:
        feeds = self.load_sources()
        if not feeds:
            return False
        try:
            await _fetch_with_retry(feeds[0]["url"], max_retries=1)
            return True
        except Exception:
            return False

    async def _fetch_one(self, feed_config: dict[str, Any], limit: int) -> list[Document]:
        url = feed_config["url"]
        feed_name = feed_config.get("name", url)
        category = feed_config.get("category", "")
        raw = await _fetch_with_retry(url)
        docs: list[Document] = []
        for entry in raw.entries[:limit]:
            article_url = entry.get("link", "").strip()
            if article_url and article_url in self._seen_urls:
                continue
            if article_url:
                self._seen_urls.add(article_url)
            published_dt = self._parse_pub_date(entry)
            doc = Document(
                source=f"rss:{feed_name}",
                source_type="rss",
                title=entry.get("title", ""),
                content=entry.get("summary", ""),
                url=article_url,
                author=entry.get("author", "") or raw.feed.get("title", feed_name),
                published_at=published_dt,
                language="zh",
                metadata={"feed_name": feed_name, "category": category, "feed_url": url},
                raw=dict(entry),
            )
            docs.append(doc)
        return docs

    @staticmethod
    def _parse_pub_date(entry: Any) -> datetime | None:
        from time import mktime
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            try:
                return datetime.fromtimestamp(mktime(entry.published_parsed), tz=timezone.utc)
            except Exception:
                pass
        return None

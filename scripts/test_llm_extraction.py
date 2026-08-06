#!/usr/bin/env python3
"""Validate LLM investment-signal extraction on live connector articles.

Usage:
    cd aaip && python scripts/test_llm_extraction.py

Fetches 5 RSS articles plus 5 Yahoo Finance articles, runs the LLM
extractor on each, and writes ``docs/llm_extraction_report.md``.
"""

# ruff: noqa: ANN401, PLC0415, PLR0912, PLR0915, T201, UP017

from __future__ import annotations

import asyncio
import json
import socket
import sys
from collections import Counter
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT / "src"))

_LOCAL_TZ = timezone(timedelta(hours=8))
_FIELDS = ("region", "industry", "asset", "entity", "keywords")
_CACHE_PATH = _PROJECT / "docs" / "sample_documents.json"
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)

# feedparser runs inside an executor and has no HTTP timeout of its own.
socket.setdefaulttimeout(10.0)


def _now_text() -> str:
    utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    local = datetime.now(_LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S")
    return f"{local} (Asia/Shanghai), {utc}"


def _load_documents_from_cache() -> list[Any]:
    """Load previously fetched documents from the local JSON cache."""
    if not _CACHE_PATH.exists():
        return []
    try:
        from aaip.domain.models import Document

        raw = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        return [Document.model_validate(item) for item in raw]
    except Exception as exc:
        print(f"Failed to load document cache: {exc}")
        return []


def _save_documents_to_cache(docs: list[Any]) -> None:
    """Persist fetched documents so later runs can skip connector fetching."""
    payload = [doc.model_dump(mode="json") for doc in docs]
    _CACHE_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


async def _fetch_rss(limit: int) -> list[Any]:
    """Fetch RSS entries with a bounded HTTP timeout per feed."""
    from time import mktime

    import feedparser
    import httpx

    from aaip.connectors import RSSConnector
    from aaip.domain.models import Document

    def parse_feed(url: str) -> Any:
        response = httpx.get(
            url,
            headers={"User-Agent": _USER_AGENT},
            timeout=15.0,
            follow_redirects=True,
        )
        response.raise_for_status()
        return feedparser.parse(response.content)

    connector = RSSConnector()
    feeds = connector.load_sources()
    results = await asyncio.gather(
        *(asyncio.to_thread(parse_feed, feed["url"]) for feed in feeds),
        return_exceptions=True,
    )

    docs: list[Document] = []
    for feed, result in zip(feeds, results, strict=True):
        if isinstance(result, Exception):
            print(f"RSS feed {feed.get('name')} failed: {result}")
            continue
        for entry in result.entries:
            published_dt = None
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                with suppress(Exception):
                    published_dt = datetime.fromtimestamp(
                        mktime(entry.published_parsed), tz=timezone.utc
                    )
            doc = Document(
                source=f"rss:{feed.get('name')}",
                source_type="rss",
                title=entry.get("title", ""),
                content=entry.get("summary", ""),
                url=entry.get("link", "").strip(),
                author=entry.get("author", ""),
                published_at=published_dt,
                language="zh",
                metadata={"feed_name": feed.get("name"), "feed_url": feed.get("url")},
            )
            docs.append(doc)
            if len(docs) >= limit:
                return docs
    return docs


async def _fetch_market_news(limit: int) -> tuple[list[Any], str]:
    """Fetch market news via Yahoo Finance's free API."""
    from aaip.connectors import YFinanceConnector

    yf = YFinanceConnector()
    try:
        docs = await yf.fetch(
            {"symbol": "finance", "limit": limit * 2, "fetch_content": True}
        )
    finally:
        await yf.close()
    return docs[:limit], "yfinance"


async def _run_extraction(
    docs: list[Any],
    extractor: Any,
    missing_key: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for index, doc in enumerate(docs, 1):
        content_len = len(doc.content or "")
        print(
            f"[{index}/{len(docs)}] language={doc.language} "
            f"content_len={content_len} title={doc.title}"
        )
        entry: dict[str, Any] = {"index": index, "doc": doc, "signal": None, "error": None}
        if missing_key:
            entry["error"] = "DeepSeek API key not configured (AAIP_LLM_API_KEY)"
        else:
            try:
                entry["signal"] = await extractor.extract(doc)
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
        results.append(entry)
    return results


def _frequency_rows(results: list[dict[str, Any]]) -> dict[str, list[tuple[str, int]]]:
    counters = {field: Counter() for field in _FIELDS}
    for entry in results:
        signal = entry["signal"]
        if signal is None:
            continue
        for field in _FIELDS:
            for value in getattr(signal, field):
                counters[field][value] += 1
    return {
        field: sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        for field, counter in counters.items()
    }


async def run() -> None:
    """Fetch articles, run extraction, and write the Markdown report."""
    from dotenv import load_dotenv

    load_dotenv()

    from aaip.config.settings import settings
    from aaip.nlp.llm_extractor import LLMInformationExtractor

    api_key = (settings.llm_api_key or "").strip()
    missing_key = not api_key or api_key.lower() in {
        "sk-...",
        "changeme",
        "your-api-key",
    }

    docs = _load_documents_from_cache()
    if docs:
        print(f"Loaded {len(docs)} documents from cache: {_CACHE_PATH}")
        rss_docs = [d for d in docs if d.source_type == "rss"]
        market_docs = [d for d in docs if d.source_type != "rss"]
        market_source = "cache"
    else:
        print("Fetching RSS articles...")
        try:
            rss_docs = await asyncio.wait_for(_fetch_rss(5), timeout=45)
        except TimeoutError:
            print("RSS fetch timed out; using 0 articles")
            rss_docs = []
        print("Fetching Yahoo Finance articles...")
        try:
            market_docs, market_source = await asyncio.wait_for(
                _fetch_market_news(5), timeout=120
            )
        except TimeoutError:
            print("Yahoo Finance fetch timed out; using 0 articles")
            market_docs, market_source = [], "timeout"
        docs = rss_docs + market_docs
        _save_documents_to_cache(docs)

    extractor = LLMInformationExtractor() if not missing_key else None
    try:
        results = await _run_extraction(docs, extractor, missing_key)
    finally:
        if extractor is not None:
            await extractor.close()

    report: list[str] = []
    append = report.append

    append("# AAIP LLM Extraction Report\n")
    append(f"**Generated:** {_now_text()}\n")
    append("---\n")
    append(f"- **RSS articles:** {len(rss_docs)}\n")
    append(f"- **Yahoo Finance articles:** {len(market_docs)} ({market_source})\n")
    append(f"- **Total articles:** {len(docs)}\n")
    extracted_count = sum(1 for r in results if r["signal"] is not None)
    append(f"- **Successfully extracted:** {extracted_count}\n")
    if missing_key:
        append(
            "\n> **Note:** DeepSeek API key is not configured. Extraction was "
            "skipped; set `AAIP_LLM_API_KEY` in `.env` and rerun.\n"
        )

    for entry in results:
        doc = entry["doc"]
        append("\n---\n")
        append(f"## Article {entry['index']}\n")
        append(f"- **Title:** {doc.title or '(no title)'}\n")
        append(f"- **Language:** {doc.language or 'unknown'}\n")
        append(f"- **Source:** {doc.source}\n")
        if doc.url:
            append(f"- **URL:** {doc.url}\n")
        if entry["error"]:
            append(f"- **Extraction:** failed ({entry['error']})\n")
        else:
            signal_json = json.dumps(
                entry["signal"].model_dump(),
                ensure_ascii=False,
                indent=2,
            )
            append("\n**Extracted JSON:**\n\n```json\n" + signal_json + "\n```\n")

    append("\n---\n")
    append("## Frequency Summary\n")
    frequencies = _frequency_rows(results)
    for field in _FIELDS:
        append(f"\n### {field.title()}\n")
        rows = frequencies[field]
        if not rows:
            append("_No values extracted._\n")
        else:
            for value, count in rows:
                append(f"- {value}: {count}\n")

    out_path = _PROJECT / "docs" / "llm_extraction_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report), encoding="utf-8")
    print(f"\nReport written to: {out_path}")

    print("=" * 60)
    print(f"  RSS articles:            {len(rss_docs)}")
    print(f"  Yahoo Finance articles: {len(market_docs)} ({market_source})")
    print(f"  Successfully extracted:   {extracted_count}/{len(docs)}")
    print("=" * 60)
    if missing_key:
        print("\nNOTE: Set AAIP_LLM_API_KEY in .env, then rerun for live extraction.")


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()

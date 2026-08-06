#!/usr/bin/env python3
"""Standalone test script for the YFinance connector.

Usage:
    cd aaip && python scripts/test_yfinance.py

Output:
    Writes a Markdown report to ``docs/test_yfinance_report.md``
    and prints article details to stdout.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Ensure ``src`` is on the import path so we can import ``aaip``
_PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT / "src"))

_LOCAL_TZ = timezone(timedelta(hours=8))


def _first_n_words(text: str, n: int = 800) -> str:
    """Return the first *n* whitespace-separated words of *text*."""
    words = text.split()
    return " ".join(words[:n])


async def run() -> None:
    """Fetch today's YFinance news and write a Markdown report."""

    from aaip.connectors import YFinanceConnector

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    today = datetime.now(_LOCAL_TZ).date()

    yf = YFinanceConnector()
    all_docs = await yf.fetch({"symbol": "AAPL", "limit": 10})

    def _is_today(doc) -> bool:
        if not doc.published_at:
            return False
        return doc.published_at.astimezone(_LOCAL_TZ).date() == today

    todays = [d for d in all_docs if _is_today(d)]
    docs = todays[:2]
    await yf.close()

    report: list[str] = []
    append = report.append

    append("# AAIP YFinance Connector Test Report\n")
    append(f"**Generated:** {now}\n")
    append(f"**Local date:** {today} (Asia/Shanghai)\n")
    append("---\n")
    append(f"- **Fetched articles:** {len(all_docs)}\n")
    append(f"- **Today's articles:** {len(todays)}\n")
    append(f"- **Articles shown:** {len(docs)}\n\n")

    for i, doc in enumerate(docs, 1):
        pub = (
            doc.published_at.astimezone(_LOCAL_TZ).strftime("%Y-%m-%d %H:%M")
            if doc.published_at
            else "N/A"
        )
        content = _first_n_words(doc.content or "", 800)
        print("-" * 40)
        print(f"Title: {doc.title}")
        print(f"Source: {doc.source}")
        print(f"Publish Time: {pub}")
        print(f"URL: {doc.url}")
        print(f"Content ({len(content.split())} words):")
        print(content)
        print("-" * 40)
        print()

        append(f"## Article {i}\n")
        append(f"- **Title:** {doc.title}\n")
        append(f"- **Source:** {doc.source}\n")
        append(f"- **Publish Time:** {pub}\n")
        append(f"- **URL:** {doc.url}\n")
        append(f"- **Content ({len(content.split())} words):**\n\n{content}\n")

    append("\n---\n")
    append("## Summary\n\n")
    append(f"- **Connector:** yfinance (no API key required)\n")
    append(f"- **Total feeds loaded:** 1 (Yahoo Finance)\n")
    append(f"- **Total articles collected:** {len(all_docs)} fetched, {len(docs)} shown\n")

    out_path = _PROJECT / "docs" / "test_yfinance_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report), encoding="utf-8")
    print(f"\nReport written to: {out_path}")


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()

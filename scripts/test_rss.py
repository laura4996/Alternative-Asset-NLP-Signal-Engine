#!/usr/bin/env python3
"""Standalone test script for RSS and YFinance connectors.

Usage:
    cd aaip && python scripts/test_rss.py

Output:
    Writes a Markdown report to ``docs/test_rss_report.md``
    and prints a summary to stdout.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Ensure ``src`` is on the import path so we can import ``aaip``
_PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT / "src"))


async def run() -> None:
    """Execute the connector tests and write a Markdown report."""

    from aaip.connectors import RSSConnector, YFinanceConnector

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    report: list[str] = []
    append = report.append

    # -- Header ------------------------------------------------------

    append("# AAIP Connector Test Report\n")
    append(f"**Generated:** {now}\n")
    append("**Scope:** Today's news via RSS (chinanews) & YFinance\n")
    append("---\n")

    # -- RSS Connector ------------------------------------------------

    append("## 1. RSS Connector\n")

    rss = RSSConnector()
    feeds = rss.load_sources()
    append(f"- **Feeds configured:** {len(feeds)}\n")
    for f in feeds:
        append(f"  - {f['name']} ({f['url']})\n")

    rss_docs = await rss.fetch({"limit_per_feed": 10, "reset_dedup": True})
    append(f"- **Articles collected:** {len(rss_docs)}\n")
    append("\n")

    for i, doc in enumerate(rss_docs, 1):
        pub = doc.published_at.strftime("%Y-%m-%d %H:%M") if doc.published_at else "N/A"
        summary = (doc.content or "")[:800].replace("\n", " ")
        append("---\n")
        append(f"### Article {i}\n\n")
        append(f"- **Title:** {doc.title}\n")
        append(f"- **Source:** {doc.source}\n")
        append(f"- **Publish Time:** {pub}\n")
        append(f"- **URL:** {doc.url}\n")
        append(f"- **Summary:** {summary}\n")

    # -- YFinance Connector (today's news, full content) ---------------

    append("\n## 2. YFinance Connector (today, full content)\n")

    yf = YFinanceConnector()
    yf_all = await yf.fetch({"symbol": "AAPL", "limit": 10})
    today = datetime.now(timezone(timedelta(hours=8))).date()
    def _is_today(doc) -> bool:
        if not doc.published_at:
            return False
        local = doc.published_at.astimezone(timezone(timedelta(hours=8)))
        return local.date() == today

    yf_docs = [d for d in yf_all if _is_today(d)][:2]
    append(f"- **Symbol:** AAPL\n")
    append(f"- **Fetched:** {len(yf_all)} (today: {sum(1 for d in yf_all if _is_today(d))})\n")
    append(f"- **Articles shown (today):** {len(yf_docs)}\n\n")

    for i, doc in enumerate(yf_docs, 1):
        pub = doc.published_at.strftime("%Y-%m-%d %H:%M") if doc.published_at else "N/A"
        content = (doc.content or "").replace("\n", " ")
        append("---\n")
        append(f"### Article {i}\n\n")
        append(f"- **Title:** {doc.title}\n")
        append(f"- **Source:** {doc.source}\n")
        append(f"- **Publish Time:** {pub}\n")
        append(f"- **URL:** {doc.url}\n")
        append(f"- **Content:** {content}\n")

    await yf.close()

    # -- Summary ------------------------------------------------------

    append("\n---\n")
    append("## Summary\n\n")
    append(f"- **Total feeds loaded:** {len(feeds)}\n")
    append(f"- **Total articles collected:** {len(rss_docs) + len(yf_docs)}\n")
    append(f"  - RSS: {len(rss_docs)}\n")
    append(f"  - YFinance (AAPL): {len(yf_docs)}\n")

    # -- Write report -------------------------------------------------

    out_path = _PROJECT / "docs" / "test_rss_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report), encoding="utf-8")
    print(f"\nReport written to: {out_path}")

    # -- Console summary ----------------------------------------------

    print("=" * 60)
    print(f"  Total feeds loaded:    {len(feeds)}")
    print(f"  Total articles:        {len(rss_docs) + len(yf_docs)}")
    print(f"    - RSS:               {len(rss_docs)}")
    print(f"    - YFinance (AAPL):   {len(yf_docs)}")
    print("=" * 60)

    for doc in rss_docs[:3]:
        print(f"\n  [{doc.source}] {doc.title}")
        print(f"    Published: {doc.published_at or 'N/A'}")
    if yf_docs:
        print(f"\n  [{yf_docs[0].source}] {yf_docs[0].title}")
        print(f"    Published: {yf_docs[0].published_at or 'N/A'}")


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()

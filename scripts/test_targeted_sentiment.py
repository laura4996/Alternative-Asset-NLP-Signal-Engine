#!/usr/bin/env python3
"""Validate LLM extraction plus targeted FinBERT sentiment on live articles.

Usage:
    cd aaip && python scripts/test_targeted_sentiment.py
    python scripts/test_targeted_sentiment.py --rebuild

The first command fetches 5 RSS plus 5 Yahoo Finance articles, runs LLM
extraction and targeted FinBERT sentiment, and writes both a JSON results
cache and ``docs/targeted_sentiment_report.md``. ``--rebuild`` regenerates the
report from the saved results without rerunning extraction or sentiment.
"""

# ruff: noqa: ANN401, PLC0415, PLR0912, PLR0915, T201

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

_PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT / "src"))
sys.path.insert(0, str(_PROJECT / "scripts"))

_RESULTS_PATH = _PROJECT / "docs" / "targeted_sentiment_results.json"

from test_llm_extraction import (  # noqa: E402
    _fetch_market_news,
    _fetch_rss,
    _load_documents_from_cache,
    _now_text,
    _save_documents_to_cache,
)


def _truncate(text: str, limit: int = 120) -> str:
    """Collapse whitespace and cap a long context for table display."""
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 1]}..."


async def _load_or_fetch_documents() -> tuple[list[Any], list[Any], list[Any], str]:
    docs = _load_documents_from_cache()
    if docs:
        print(f"Loaded {len(docs)} documents from cache")
        rss_docs = [d for d in docs if d.source_type == "rss"]
        market_docs = [d for d in docs if d.source_type != "rss"]
        return docs, rss_docs, market_docs, "cache"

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
    return docs, rss_docs, market_docs, market_source


def _write_mention_section(lines: list[str], result: Any) -> None:
    append = lines.append
    append("\n**Mention Sentiment:**\n")
    append("| matched_text | category | label | score | confidence |")
    append("|---|---|---|---|---|")
    for mention in result.mentions:
        append(
            f"| {mention.matched_text} | {mention.category} | "
            f"{mention.sentiment_label.value} | {mention.sentiment_score} | "
            f"{mention.confidence} |"
        )
    append("\nContext windows:")
    for index, mention in enumerate(result.mentions, 1):
        append(f"{index}. `{_truncate(mention.context_window, 200)}`")


def _write_document_overall_section(lines: list[str], result: Any) -> None:
    append = lines.append
    append("\n**Document Overall:**\n")
    append(f"- **weighted_score:** {result.document_overall.weighted_score}")
    append(f"- **label:** {result.document_overall.label.value}")


def _global_weighted_score(results: list[dict[str, Any]]) -> float:
    weighted = 0.0
    total_weight = 0
    for entry in results:
        doc = entry["doc"]
        result = entry["result"]
        if result is None:
            continue
        for mention in result.mentions:
            target = mention.matched_text.strip().lower()
            weight = max(1, (doc.content or "").lower().count(target))
            weighted += mention.sentiment_score * weight
            total_weight += weight
    if total_weight == 0:
        return 0.0
    return round(weighted / total_weight, 4)


def _write_global_sections(lines: list[str], results: list[dict[str, Any]]) -> None:
    from aaip.domain.models import DocumentOverallSentiment
    from aaip.nlp.targeted_sentiment import (
        _aggregate_entities,
        _insight_summary,
        _label_for_score,
    )

    mentions = [
        mention
        for entry in results
        if entry["result"] is not None
        for mention in entry["result"].mentions
    ]
    append = lines.append
    append("\n---\n")
    append("## Global Aggregation (All Articles)\n")
    if not mentions:
        append("\n_No mentions across all articles._\n")
        return

    score = _global_weighted_score(results)
    overall = DocumentOverallSentiment(
        weighted_score=score,
        label=_label_for_score(score),
    )

    append("\n**Entity Aggregation:**\n")
    append("| entity | category | count | avg | positive | neutral | negative |")
    append("|---|---|---|---|---|---|---|")
    entity_rows = _aggregate_entities(mentions)
    for row in entity_rows:
        append(
            f"| {row.entity} | {row.category} | {row.mention_count} | "
            f"{row.average_sentiment} | {row.positive_count} | "
            f"{row.neutral_count} | {row.negative_count} |"
        )

    append("\n**Insight Summary:**\n")
    insight = _insight_summary(mentions, overall)
    append(f"- **weighted_score (all mentions):** {overall.weighted_score}")
    append(f"- **label:** {overall.label.value}")
    append(f"- **key_positive_driver:** {insight.key_positive_driver or '-'}")
    append(f"- **key_negative_driver:** {insight.key_negative_driver or '-'}")
    conflicting = ", ".join(insight.conflicting_signals) or "-"
    append(f"- **conflicting_signals:** {conflicting}")
    append(f"- **recommendation:** {insight.recommendation.value}")


def _write_report(
    results: list[dict[str, Any]],
    market_source: str = "results-cache",
    models: list[str] | None = None,
    missing_key: bool = False,
) -> None:
    docs = [entry["doc"] for entry in results]
    rss_docs = [doc for doc in docs if doc.source_type == "rss"]
    market_docs = [doc for doc in docs if doc.source_type != "rss"]
    extracted_count = sum(1 for entry in results if entry["signal"] is not None)
    sentiment_count = sum(1 for entry in results if entry["result"] is not None)

    report: list[str] = []
    append = report.append
    append("# AAIP Targeted Sentiment Report\n")
    append(f"**Generated:** {_now_text()}\n")
    append("---\n")
    append(f"- **RSS articles:** {len(rss_docs)}")
    append(f"- **Yahoo Finance articles:** {len(market_docs)} ({market_source})")
    append(f"- **Total articles:** {len(docs)}")
    append(f"- **Extraction success:** {extracted_count}/{len(docs)}")
    append(f"- **Sentiment success:** {sentiment_count}/{len(docs)}")
    for model in sorted(models or []):
        append(f"- **FinBERT model:** `{model}`")
    if missing_key:
        append(
            "\n> **Note:** DeepSeek API key is not configured. Extraction was "
            "skipped; set `AAIP_LLM_API_KEY` in `.env` and rerun.\n"
        )

    for entry in results:
        doc = entry["doc"]
        append("\n---\n")
        append(f"## Article {entry['index']}\n")
        append(f"- **Title:** {doc.title or '(no title)'}")
        append(f"- **Language:** {doc.language or 'unknown'}")
        append(f"- **Source:** {doc.source}")
        if doc.url:
            append(f"- **URL:** {doc.url}")
        if entry["extraction_error"]:
            append(f"- **Extraction:** failed ({entry['extraction_error']})")
            continue
        signal_json = json.dumps(
            entry["signal"].model_dump(),
            ensure_ascii=False,
            indent=2,
        )
        append("\n**Extraction JSON:**\n\n```json\n" + signal_json + "\n```\n")
        if entry["sentiment_error"]:
            append(
                f"\n**Targeted Sentiment:** failed "
                f"({entry['sentiment_error']})"
            )
            continue
        _write_mention_section(report, entry["result"])
        _write_document_overall_section(report, entry["result"])

    _write_global_sections(report, results)

    out_path = _PROJECT / "docs" / "targeted_sentiment_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report), encoding="utf-8")
    print(f"\nReport written to: {out_path}")


async def run() -> None:
    """Fetch articles, run extraction and sentiment, write the report."""
    from dotenv import load_dotenv

    load_dotenv()

    from aaip.config.settings import settings
    from aaip.nlp.llm_extractor import LLMInformationExtractor
    from aaip.nlp.targeted_sentiment import analyze, get_finbert

    api_key = (settings.llm_api_key or "").strip()
    missing_key = not api_key or api_key.lower() in {
        "sk-...",
        "changeme",
        "your-api-key",
    }

    docs, rss_docs, market_docs, market_source = await _load_or_fetch_documents()

    finbert_by_language: dict[str, Any] = {}
    for language in ("zh", "en"):
        try:
            client = get_finbert(language)
            client.predict("test")
            finbert_by_language[language] = client
            print(f"FinBERT model loaded for {language}: {client.model}")
        except Exception as exc:
            print(f"FinBERT model failed for {language}: {exc}")
            finbert_by_language[language] = exc

    extractor = LLMInformationExtractor() if not missing_key else None
    try:
        results: list[dict[str, Any]] = []
        for index, doc in enumerate(docs, 1):
            print(
                f"[{index}/{len(docs)}] language={doc.language} "
                f"title={doc.title}"
            )
            entry: dict[str, Any] = {
                "index": index,
                "doc": doc,
                "signal": None,
                "extraction_error": None,
                "result": None,
                "sentiment_error": None,
            }
            if missing_key:
                entry["extraction_error"] = (
                    "DeepSeek API key not configured (AAIP_LLM_API_KEY)"
                )
            else:
                try:
                    entry["signal"] = await extractor.extract(doc)
                except Exception as exc:
                    entry["extraction_error"] = f"{type(exc).__name__}: {exc}"

            if entry["signal"] is not None:
                language = (doc.language or "unknown").lower()
                client = finbert_by_language.get(language, get_finbert(language))
                if isinstance(client, Exception):
                    entry["sentiment_error"] = f"{type(client).__name__}: {client}"
                else:
                    try:
                        entry["result"] = analyze(
                            doc, entry["signal"], finbert=client
                        )
                    except Exception as exc:
                        entry["sentiment_error"] = f"{type(exc).__name__}: {exc}"
            results.append(entry)
    finally:
        if extractor is not None:
            await extractor.close()

    _RESULTS_PATH.write_text(
        json.dumps(
            [
                {
                    "index": entry["index"],
                    "doc": entry["doc"].model_dump(mode="json"),
                    "signal": (
                        entry["signal"].model_dump(mode="json")
                        if entry["signal"] is not None
                        else None
                    ),
                    "extraction_error": entry["extraction_error"],
                    "result": (
                        entry["result"].model_dump(mode="json")
                        if entry["result"] is not None
                        else None
                    ),
                    "sentiment_error": entry["sentiment_error"],
                }
                for entry in results
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    models = [
        client.model
        for client in finbert_by_language.values()
        if not isinstance(client, Exception)
    ]
    _write_report(
        results,
        market_source=market_source,
        models=models,
        missing_key=missing_key,
    )

    print("=" * 60)
    print(f"  RSS articles:              {len(rss_docs)}")
    print(f"  Yahoo Finance articles:  {len(market_docs)} ({market_source})")
    extracted = sum(1 for entry in results if entry["signal"] is not None)
    sentiment = sum(1 for entry in results if entry["result"] is not None)
    print(f"  Extraction success:        {extracted}/{len(docs)}")
    print(f"  Sentiment success:         {sentiment}/{len(docs)}")
    print("=" * 60)
    if missing_key:
        print("\nNOTE: Set AAIP_LLM_API_KEY in .env, then rerun for live extraction.")


def rebuild() -> None:
    """Regenerate the report from saved results without rerunning models."""
    from aaip.domain.models import Document, InvestmentSignal, TargetedSentimentResult

    if not _RESULTS_PATH.exists():
        message = f"Results cache not found: {_RESULTS_PATH}"
        raise FileNotFoundError(message)
    raw = json.loads(_RESULTS_PATH.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for item in raw:
        results.append(
            {
                "index": item["index"],
                "doc": Document.model_validate(item["doc"]),
                "signal": (
                    InvestmentSignal.model_validate(item["signal"])
                    if item["signal"] is not None
                    else None
                ),
                "extraction_error": item["extraction_error"],
                "result": (
                    TargetedSentimentResult.model_validate(item["result"])
                    if item["result"] is not None
                    else None
                ),
                "sentiment_error": item["sentiment_error"],
            }
        )
    models = sorted(
        {
            mention.model
            for entry in results
            if entry["result"] is not None
            for mention in entry["result"].mentions
        }
    )
    _write_report(results, market_source="results-cache", models=models)
    print(f"Rebuilt report from {len(results)} saved results")


def main() -> None:
    if "--rebuild" in sys.argv:
        rebuild()
    else:
        asyncio.run(run())


if __name__ == "__main__":
    main()

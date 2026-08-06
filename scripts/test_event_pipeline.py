#!/usr/bin/env python3
"""Validate the LLM -> event -> rule -> FinBERT event pipeline.

Usage:
    cd aaip && python scripts/test_event_pipeline.py
    python scripts/test_event_pipeline.py --rebuild

The live run loads ``docs/sample_documents.json``, runs LLM extraction, and
for every extracted mention builds a sentence window, finds top-3 semantic
event matches, applies the rule score, runs targeted FinBERT, and fuses the
scores. Results are saved to ``docs/event_pipeline_results.json`` and the
report is written to ``docs/event_pipeline_report.md``. The same run also
writes the investment research report to ``reports/aaip_report.md`` and
``reports/aaip_report.html``.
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

_RESULTS_PATH = _PROJECT / "docs" / "event_pipeline_results.json"
_REPORT_PATH = _PROJECT / "docs" / "event_pipeline_report.md"

from test_llm_extraction import _load_documents_from_cache, _now_text  # noqa: E402


class RecordingMatcher:
    """Wrap a semantic matcher and record every match call in order."""

    def __init__(self, matcher: Any) -> None:
        self._inner = matcher
        self.calls: list[list[dict[str, Any]]] = []

    def match(self, text: str) -> list[dict[str, Any]]:
        matches = self._inner.match(text)
        self.calls.append(matches)
        return matches


def _truncate(text: str, limit: int = 400) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 1]}..."


def _write_report(
    results: list[dict[str, Any]],
    models: list[str] | None = None,
    missing_key: bool = False,
) -> None:
    docs = [entry["doc"] for entry in results]
    extracted_count = sum(1 for entry in results if entry["signal"] is not None)
    pipeline_count = sum(1 for entry in results if entry["result"] is not None)

    report: list[str] = []
    append = report.append
    append("# AAIP Event Pipeline Report\n")
    append(f"**Generated:** {_now_text()}\n")
    append("---\n")
    append(f"- **Sample articles:** {len(docs)}")
    append(f"- **Extraction success:** {extracted_count}/{len(docs)}")
    append(f"- **Event pipeline success:** {pipeline_count}/{len(docs)}")
    for model in sorted(models or []):
        append(f"- **FinBERT model:** `{model}`")
    append("- **Semantic model:** `intfloat/multilingual-e5-small`")
    append("- **Fusion:** `final_score = 0.6 * finbert_score + 0.4 * rule_score`")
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
                f"\n**Event Pipeline:** failed "
                f"({entry['sentiment_error']})"
            )
            continue

        result = entry["result"]
        matches = entry.get("matches") or []
        for index, mention in enumerate(result.mentions, 1):
            top_matches = matches[index - 1] if index - 1 < len(matches) else []
            append(
                f"\n### Mention {index}: {mention.matched_text} "
                f"({mention.category})\n"
            )
            append(
                f"**Sentence Window:**\n\n> {_truncate(mention.context_window)}"
            )
            append("\n**Top-3 Semantic Matches:**\n")
            append("| rank | canonical_event | matched_alias | similarity |")
            append("|---|---|---|---|")
            if top_matches:
                for rank, match in enumerate(top_matches, 1):
                    append(
                        f"| {rank} | {match['canonical_event']} | "
                        f"{match['matched_alias']} | {match['similarity']} |"
                    )
            else:
                append("| - | - | - | - |")
            append(
                f"\n**Chosen Canonical Event:** "
                f"{mention.matched_event or '-'}\n"
            )
            append(f"- **Rule Score:** {mention.rule_score}")
            append(f"- **Rule Polarity:** {mention.rule_polarity or '-'}")
            append(f"- **FinBERT Score:** {mention.sentiment_score}")
            append(f"- **Final Score:** {mention.final_score}")

    _REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _REPORT_PATH.write_text("\n".join(report), encoding="utf-8")
    print(f"\nReport written to: {_REPORT_PATH}")


async def run() -> None:
    """Run the event pipeline on the sample documents and write the report."""
    from dotenv import load_dotenv

    load_dotenv()

    from aaip.config.settings import settings
    from aaip.nlp.llm_extractor import LLMInformationExtractor
    from aaip.nlp.rule_scorer import RuleScorer
    from aaip.nlp.semantic_matcher import SemanticMatcher
    from aaip.nlp.targeted_sentiment import analyze, get_finbert

    api_key = (settings.llm_api_key or "").strip()
    missing_key = not api_key or api_key.lower() in {
        "sk-...",
        "changeme",
        "your-api-key",
    }

    docs = _load_documents_from_cache()
    if not docs:
        message = (
            "No sample documents found in docs/sample_documents.json; "
            "run scripts/test_llm_extraction.py first."
        )
        print(message)
        return

    matcher = SemanticMatcher()
    scorer = RuleScorer()
    print("Warming up E5 semantic matcher (downloads on first run)...")
    matcher.match("warmup: approval and funding")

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
                "matches": [],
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
                        recorder = RecordingMatcher(matcher)
                        entry["result"] = analyze(
                            doc,
                            entry["signal"],
                            finbert=client,
                            matcher=recorder,
                            scorer=scorer,
                        )
                        entry["matches"] = recorder.calls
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
                    "matches": entry["matches"],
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
    _write_report(results, models=models, missing_key=missing_key)

    from aaip.reporting import generate_reports

    markdown_path, html_path = generate_reports(
        [entry["doc"] for entry in results],
        [entry["signal"] for entry in results],
        [entry["result"] for entry in results],
        _PROJECT / "reports",
        matches=[entry["matches"] for entry in results],
        finbert_models=models,
        semantic_model=matcher.model_name,
    )
    print(f"Research report written to: {markdown_path}")
    print(f"HTML report written to: {html_path}")

    print("=" * 60)
    print(f"  Sample articles:          {len(docs)}")
    extracted = sum(1 for entry in results if entry["signal"] is not None)
    pipeline = sum(1 for entry in results if entry["result"] is not None)
    print(f"  Extraction success:       {extracted}/{len(docs)}")
    print(f"  Event pipeline success:   {pipeline}/{len(docs)}")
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
                "matches": item.get("matches", []),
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
    _write_report(results, models=models)
    from aaip.reporting import generate_reports

    markdown_path, html_path = generate_reports(
        [entry["doc"] for entry in results],
        [entry["signal"] for entry in results],
        [entry["result"] for entry in results],
        _PROJECT / "reports",
        matches=[entry["matches"] for entry in results],
        finbert_models=models,
    )
    print(f"Rebuilt event report from {len(results)} saved results")
    print(f"Research report written to: {markdown_path}")
    print(f"HTML report written to: {html_path}")


def main() -> None:
    if "--rebuild" in sys.argv:
        rebuild()
    else:
        asyncio.run(run())


if __name__ == "__main__":
    main()

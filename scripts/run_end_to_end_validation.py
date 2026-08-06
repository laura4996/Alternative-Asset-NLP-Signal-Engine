#!/usr/bin/env python3
"""End-to-end weekly validation run for the AAIP MVP.

The runner uses the existing connectors, NLP modules, and report template
without modifying them. It collects recent documents from all enabled
connectors, runs the complete LLM/event/sentiment pipeline per document,
records every exception, and writes:

- logs/pipeline_validation.log
- reports/weekly_aaip_report.md
- reports/weekly_aaip_report.html
- reports/quality_check.md

Usage:
    python scripts/run_end_to_end_validation.py
    python scripts/run_end_to_end_validation.py --collect-only
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import socket
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT / "src"))

MAX_DOCUMENTS = 100
MAX_AGE_DAYS = 7
_LOG_PATH = _PROJECT / "logs" / "pipeline_validation.log"
_REPORTS_DIR = _PROJECT / "reports"
_WEEKLY_MD = _REPORTS_DIR / "weekly_aaip_report.md"
_WEEKLY_HTML = _REPORTS_DIR / "weekly_aaip_report.html"
_QUALITY_PATH = _REPORTS_DIR / "quality_check.md"
_BUILD_DIR = _REPORTS_DIR / ".weekly_report_build"
_LOCAL_TZ = timezone(timedelta(hours=8))
_STAGE_ORDER = (
    "Connector",
    "Language Detection",
    "LLM Extraction",
    "Sentence Window",
    "Semantic Matching",
    "Rule Layer",
    "Targeted FinBERT",
    "Score Fusion",
    "Asset Aggregation",
    "Report Generation",
)
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


@dataclass
class StageStats:
    """Per-stage success and timing counters."""

    name: str
    input_count: int = 0
    output_count: int = 0
    total_ms: float = 0.0
    error_count: int = 0

    def add_time(self, ms: float) -> None:
        self.total_ms += max(0.0, ms)

    @property
    def success_rate(self) -> float:
        if self.input_count <= 0:
            return 100.0
        return self.output_count / self.input_count * 100.0

    @property
    def avg_ms(self) -> float:
        if self.input_count <= 0:
            return 0.0
        return self.total_ms / self.input_count

    @property
    def loss(self) -> int:
        return max(0, self.input_count - self.output_count)


class TimingMatcher:
    """Record per-call time and output for the semantic matcher."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls: list[list[dict[str, Any]]] = []
        self.total_ms = 0.0
        self.error_count = 0

    def match(self, text: str) -> list[dict[str, Any]]:
        start = time.perf_counter()
        try:
            matches = self._inner.match(text)
            self.calls.append(matches)
            return matches
        except Exception:
            self.error_count += 1
            raise
        finally:
            self.total_ms += (time.perf_counter() - start) * 1000


class TimingRuleScorer:
    """Record per-call time for the rule scorer."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.total_ms = 0.0
        self.error_count = 0

    def score(self, top_match: Any) -> Any:
        start = time.perf_counter()
        try:
            return self._inner.score(top_match)
        except Exception:
            self.error_count += 1
            raise
        finally:
            self.total_ms += (time.perf_counter() - start) * 1000


class TimingFinBERT:
    """Record per-call time for one FinBERT client."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.total_ms = 0.0
        self.error_count = 0

    @property
    def model(self) -> str:
        return self._inner.model

    def predict(self, text: str) -> Any:
        start = time.perf_counter()
        try:
            return self._inner.predict(text)
        except Exception:
            self.error_count += 1
            raise
        finally:
            self.total_ms += (time.perf_counter() - start) * 1000


def _now_text() -> str:
    utc = datetime.now(timezone.utc).strftime(  # noqa: UP017
        "%Y-%m-%d %H:%M:%S UTC"
    )
    local = datetime.now(_LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S")
    return f"{local} (Asia/Shanghai), {utc}"


def _label(doc: Any) -> str:
    title = (doc.title or "").strip() or "(no title)"
    url = (doc.url or "").strip()
    return f"{title} | {url or doc.source}"


def _dedupe_key(doc: Any) -> str:
    url = (doc.url or "").strip().rstrip("/")
    if url:
        return f"url:{url.lower()}"
    title = (doc.title or "").strip().lower()
    source = (doc.source or "").strip().lower()
    return f"id:{source}:{title}"


def _detect_language(doc: Any) -> str:
    text = f"{doc.title or ''} {doc.content or ''}"
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return "unknown"
    cjk_count = len(_CJK_RE.findall(text))
    return "zh" if cjk_count / len(compact) > 0.35 else "en"


def _has_values(signal: Any) -> bool:
    if signal is None:
        return False
    return any(bool(values) for values in signal.model_dump().values())


def _fmt_ms(ms: float) -> str:
    return f"{ms:.1f}"


def _fmt_rate(rate: float) -> str:
    return f"{rate:.1f}%"


def _md_escape(value: Any) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ")


async def _collect_documents(
    logger: logging.Logger,
    max_docs: int = MAX_DOCUMENTS,
    max_age_days: int = MAX_AGE_DAYS,
) -> tuple[list[Any], list[tuple[str, str, str]], int, float]:
    """Fetch from all enabled connectors and apply the collection filters."""
    socket.setdefaulttimeout(20)

    from aaip.connectors import RSSConnector, YFinanceConnector

    start = time.perf_counter()
    raw: list[Any] = []

    try:
        rss = RSSConnector()
        rss_docs = await rss.fetch({"limit_per_feed": 50, "reset_dedup": True})
        raw.extend(rss_docs)
        logger.info("RSS connector returned %d documents", len(rss_docs))
    except Exception as exc:
        logger.error("doc_id=n/a | stage=Connector | error=RSS connector failed: %s", exc)

    yf: YFinanceConnector | None = None
    try:
        yf = YFinanceConnector()
        yf_docs = await yf.fetch(
            {"symbol": "finance", "limit": 50, "fetch_content": True}
        )
        raw.extend(yf_docs)
        logger.info("YFinance connector returned %d documents", len(yf_docs))

        for symbol in ("REITs", "bonds", "realestate"):
            if len(raw) >= max_docs * 2:
                break
            try:
                extra = await yf.fetch(
                    {"symbol": symbol, "limit": 50, "fetch_content": True}
                )
                raw.extend(extra)
                logger.info(
                    "YFinance connector (%s) returned %d documents",
                    symbol,
                    len(extra),
                )
            except Exception as exc:
                logger.error(
                    "doc_id=n/a | stage=Connector | "
                    "error=YFinance connector (%s) failed: %s",
                    symbol,
                    exc,
                )
    except Exception as exc:
        logger.error(
            "doc_id=n/a | stage=Connector | error=YFinance connector failed: %s",
            exc,
        )
    finally:
        if yf is not None:
            try:
                await yf.close()
            except Exception:
                pass

    fetch_ms = (time.perf_counter() - start) * 1000
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    seen: set[str] = set()
    collected: list[Any] = []
    skipped: list[tuple[str, str, str]] = []

    for doc in raw:
        if len(collected) >= max_docs:
            skipped.append((doc.id, _label(doc), "over collection cap (100)"))
            continue

        published = doc.published_at
        if published is not None:
            if published.tzinfo is None:
                published = published.replace(tzinfo=timezone.utc)
            published = published.astimezone(timezone.utc)

        if published is None:
            skipped.append(
                (
                    doc.id,
                    _label(doc),
                    "published_at unavailable; cannot confirm 7-day window",
                )
            )
            continue
        if published < cutoff:
            skipped.append(
                (
                    doc.id,
                    _label(doc),
                    f"outside 7-day window (published {published.isoformat()})",
                )
            )
            continue
        if not (doc.content or "").strip():
            skipped.append((doc.id, _label(doc), "empty document content"))
            continue

        key = _dedupe_key(doc)
        if key in seen:
            skipped.append((doc.id, _label(doc), "duplicate document"))
            continue
        seen.add(key)
        collected.append(doc)

    for doc_id, label, reason in skipped:
        logger.warning(
            "SKIP| doc_id=%s | stage=Collection | error=%s (doc=%s)",
            doc_id,
            reason,
            label,
        )

    logger.info(
        "Collection done: raw=%d collected=%d skipped=%d fetch_ms=%.1f",
        len(raw),
        len(collected),
        len(skipped),
        fetch_ms,
    )
    return collected, skipped, len(raw), fetch_ms


def _update_stats(
    stats: dict[str, StageStats],
    name: str,
    input_inc: int,
    output_inc: int,
    ms: float,
    error_inc: int = 0,
) -> None:
    stat = stats[name]
    stat.input_count += max(0, input_inc)
    stat.output_count += max(0, output_inc)
    stat.error_count += max(0, error_inc)
    stat.add_time(ms)


async def _process_documents(
    collected: list[Any],
    logger: logging.Logger,
    stats: dict[str, StageStats],
) -> tuple[list[dict[str, Any]], float]:
    """Run every document through the existing NLP pipeline stages."""
    from aaip.nlp.asset_signal_builder import CategorySignalBuilder
    from aaip.nlp.event_kb import EventKnowledgeBase
    from aaip.nlp.llm_extractor import LLMInformationExtractor
    from aaip.nlp.rule_scorer import RuleScorer
    from aaip.nlp.semantic_matcher import SemanticMatcher
    from aaip.nlp.targeted_sentiment import analyze, get_finbert, split_sentences

    matcher = SemanticMatcher()
    scorer = RuleScorer()
    builder = CategorySignalBuilder()

    try:
        EventKnowledgeBase().get_all_events()
    except Exception as exc:
        logger.error("doc_id=n/a | stage=Event Knowledge Base | error=%s", exc)

    try:
        matcher.match("warmup: approval and funding")
    except Exception as exc:
        logger.error("doc_id=warmup | stage=Semantic Matching | error=%s", exc)

    finbert_by_lang: dict[str, Any] = {}
    for language in ("zh", "en"):
        try:
            client = get_finbert(language)
            client.predict("warmup test")
            finbert_by_lang[language] = client
        except Exception as exc:
            logger.error(
                "doc_id=warmup | stage=Targeted FinBERT | "
                "error=model load failed for %s: %s",
                language,
                exc,
            )
            finbert_by_lang[language] = exc

    extractor = LLMInformationExtractor()
    runs: list[dict[str, Any]] = []
    total_doc_ms = 0.0

    try:
        for index, doc in enumerate(collected, 1):
            print(
                f"[{index}/{len(collected)}] id={doc.id} "
                f"language={doc.language} title={doc.title[:80]}",
                flush=True,
            )
            run: dict[str, Any] = {
                "index": index,
                "doc": doc,
                "signal": None,
                "result": None,
                "matches": [],
                "signals": [],
                "errors": {},
                "stage_times": {},
                "total_ms": 0.0,
            }
            doc_start = time.perf_counter()

            # Language Detection
            lang_start = time.perf_counter()
            try:
                detected = _detect_language(doc)
                if detected != "unknown" and doc.language != detected:
                    logger.info(
                        "doc_id=%s | stage=Language Detection | "
                        "info=language updated from %s to %s",
                        doc.id,
                        doc.language,
                        detected,
                    )
                    doc.language = detected
                run["language"] = detected
            except Exception as exc:
                run["errors"]["Language Detection"] = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "doc_id=%s | stage=Language Detection | error=%s",
                    doc.id,
                    exc,
                )
            lang_ms = (time.perf_counter() - lang_start) * 1000
            run["stage_times"]["Language Detection"] = lang_ms

            # LLM Extraction
            extraction_ms = 0.0
            try:
                extraction_start = time.perf_counter()
                run["signal"] = await extractor.extract(doc)
                extraction_ms = (time.perf_counter() - extraction_start) * 1000
            except Exception as exc:
                extraction_ms = (time.perf_counter() - extraction_start) * 1000
                run["errors"]["LLM Extraction"] = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "doc_id=%s | stage=LLM Extraction | error=%s",
                    doc.id,
                    exc,
                )
            run["stage_times"]["LLM Extraction"] = extraction_ms

            # Sentence Window Builder
            window_ok = False
            window_ms = 0.0
            if _has_values(run["signal"]):
                try:
                    window_start = time.perf_counter()
                    sentences = split_sentences(doc.content or "")
                    window_ms = (time.perf_counter() - window_start) * 1000
                    run["sentence_count"] = len(sentences)
                    window_ok = True
                except Exception as exc:
                    window_ms = (time.perf_counter() - window_start) * 1000
                    run["errors"]["Sentence Window"] = f"{type(exc).__name__}: {exc}"
                    logger.error(
                        "doc_id=%s | stage=Sentence Window | error=%s",
                        doc.id,
                        exc,
                    )
            run["stage_times"]["Sentence Window"] = window_ms

            # Semantic Matching + Rule Layer + Targeted FinBERT + Score Fusion
            timing_matcher = TimingMatcher(matcher)
            timing_scorer = TimingRuleScorer(scorer)
            timing_finbert: TimingFinBERT | None = None
            analyze_elapsed_ms = 0.0
            if _has_values(run["signal"]):
                language = (doc.language or "unknown").lower()
                base_client = finbert_by_lang.get(language)
                if base_client is None:
                    base_client = get_finbert(language)
                if isinstance(base_client, Exception):
                    run["errors"]["Targeted FinBERT"] = (
                        f"{type(base_client).__name__}: {base_client}"
                    )
                    logger.error(
                        "doc_id=%s | stage=Targeted FinBERT | error=%s",
                        doc.id,
                        base_client,
                    )
                else:
                    timing_finbert = TimingFinBERT(base_client)
                    try:
                        analyze_start = time.perf_counter()
                        run["result"] = analyze(
                            doc,
                            run["signal"],
                            finbert=timing_finbert,
                            matcher=timing_matcher,
                            scorer=timing_scorer,
                        )
                        analyze_elapsed_ms = (
                            time.perf_counter() - analyze_start
                        ) * 1000
                        run["matches"] = timing_matcher.calls
                    except Exception as exc:
                        analyze_elapsed_ms = (
                            time.perf_counter() - analyze_start
                        ) * 1000
                        if timing_finbert.error_count:
                            failed_stage = "Targeted FinBERT"
                        elif timing_matcher.error_count:
                            failed_stage = "Semantic Matching"
                        elif timing_scorer.error_count:
                            failed_stage = "Rule Layer"
                        else:
                            failed_stage = "Score Fusion"
                        run["errors"][failed_stage] = f"{type(exc).__name__}: {exc}"
                        logger.error(
                            "doc_id=%s | stage=%s | error=%s",
                            doc.id,
                            failed_stage,
                            exc,
                        )

            matcher_ms = timing_matcher.total_ms
            scorer_ms = timing_scorer.total_ms
            finbert_ms = timing_finbert.total_ms if timing_finbert else 0.0
            fusion_ms = max(
                0.0,
                analyze_elapsed_ms - matcher_ms - scorer_ms - finbert_ms,
            )
            run["stage_times"]["Semantic Matching"] = matcher_ms
            run["stage_times"]["Rule Layer"] = scorer_ms
            run["stage_times"]["Targeted FinBERT"] = finbert_ms
            run["stage_times"]["Score Fusion"] = fusion_ms

            # Asset Signal Builder (per-document category signals)
            asset_ms = 0.0
            if run["result"] is not None:
                try:
                    asset_start = time.perf_counter()
                    run["signals"] = builder.build(
                        doc,
                        run["signal"],
                        run["result"],
                    )
                    asset_ms = (time.perf_counter() - asset_start) * 1000
                except Exception as exc:
                    asset_ms = (time.perf_counter() - asset_start) * 1000
                    run["errors"]["Asset Aggregation"] = f"{type(exc).__name__}: {exc}"
                    logger.error(
                        "doc_id=%s | stage=Asset Aggregation | error=%s",
                        doc.id,
                        exc,
                    )
            run["stage_times"]["Asset Aggregation"] = asset_ms

            run["total_ms"] = (time.perf_counter() - doc_start) * 1000
            total_doc_ms += run["total_ms"]

            extraction_ok = _has_values(run["signal"])
            window_input = 1 if extraction_ok else 0
            window_output = 1 if (extraction_ok and window_ok) else 0
            match_ok = bool(timing_matcher.calls)
            rule_ok = bool(
                run["result"] is not None
                and any(
                    mention.matched_event for mention in run["result"].mentions
                )
            )
            finbert_ok = bool(run["result"] is not None and run["result"].mentions)
            fusion_ok = run["result"] is not None
            asset_ok = bool(run["signals"])

            _update_stats(
                stats,
                "Language Detection",
                1,
                1 if "language" in run else 0,
                lang_ms,
                error_inc=1 if "Language Detection" in run["errors"] else 0,
            )
            _update_stats(
                stats,
                "LLM Extraction",
                1,
                int(extraction_ok),
                extraction_ms,
                error_inc=1 if "LLM Extraction" in run["errors"] else 0,
            )
            _update_stats(
                stats,
                "Sentence Window",
                window_input,
                window_output,
                window_ms,
                error_inc=1 if "Sentence Window" in run["errors"] else 0,
            )
            _update_stats(
                stats,
                "Semantic Matching",
                window_input,
                int(match_ok),
                matcher_ms,
                error_inc=1 if "Semantic Matching" in run["errors"] else 0,
            )
            _update_stats(
                stats,
                "Rule Layer",
                int(match_ok),
                int(rule_ok),
                scorer_ms,
                error_inc=1 if "Rule Layer" in run["errors"] else 0,
            )
            _update_stats(
                stats,
                "Targeted FinBERT",
                window_input,
                int(finbert_ok),
                finbert_ms,
                error_inc=1 if "Targeted FinBERT" in run["errors"] else 0,
            )
            _update_stats(
                stats,
                "Score Fusion",
                int(finbert_ok),
                int(fusion_ok),
                fusion_ms,
                error_inc=1 if "Score Fusion" in run["errors"] else 0,
            )
            _update_stats(
                stats,
                "Asset Aggregation",
                int(fusion_ok),
                int(asset_ok),
                asset_ms,
                error_inc=1 if "Asset Aggregation" in run["errors"] else 0,
            )
            runs.append(run)
    finally:
        await extractor.close()

    return runs, total_doc_ms


def _write_quality_check(
    runs: list[dict[str, Any]],
    merged_signals: list[Any],
    stats: dict[str, StageStats],
    processed: int,
    successful_reports: int,
    failed_documents: int,
    total_doc_ms: float,
    total_runtime_s: float,
) -> None:
    """Write the quality-check report including pipeline health metrics."""
    lines: list[str] = []
    append = lines.append

    append("# AAIP Weekly Quality Check")
    append(f"**Generated:** {_now_text()}")
    append("---")
    append("## Summary Statistics")
    append(f"- **Total collected documents:** {processed}")
    append(f"- **Total processed documents:** {processed}")
    append(f"- **Skipped documents:** {stats['Connector'].input_count - processed}")
    append(f"- **Failed documents:** {failed_documents}")
    lang_counter: Counter[str] = Counter()
    for run in runs:
        lang_counter[(run["doc"].language or "unknown").lower()] += 1
    lang_text = ", ".join(
        f"{lang}={count}" for lang, count in sorted(lang_counter.items())
    )
    append(f"- **Language distribution:** {lang_text or 'none'}")
    append(
        f"- **Average extraction time:** "
        f"{_fmt_ms(stats['LLM Extraction'].avg_ms)} ms"
    )
    append(
        f"- **Average semantic matching time:** "
        f"{_fmt_ms(stats['Semantic Matching'].avg_ms)} ms"
    )
    append(
        f"- **Average FinBERT inference time:** "
        f"{_fmt_ms(stats['Targeted FinBERT'].avg_ms)} ms"
    )
    avg_total = total_doc_ms / processed if processed else 0.0
    append(f"- **Average total processing time:** {_fmt_ms(avg_total)} ms")

    bull = sorted(
        (s for s in merged_signals if s.fusion_score > 0),
        key=lambda s: (-s.fusion_score, s.category, s.value),
    )
    bear = sorted(
        (s for s in merged_signals if s.fusion_score < 0),
        key=lambda s: (s.fusion_score, s.category, s.value),
    )
    high_conf = sorted(
        merged_signals,
        key=lambda s: (-s.signal_confidence, -abs(s.fusion_score), s.category, s.value),
    )
    low_conf = sorted(
        merged_signals,
        key=lambda s: (s.signal_confidence, -abs(s.fusion_score), s.category, s.value),
    )

    append("")
    append("## Top 20 Strongest Bullish Signals")
    append("| Rank | Category | Signal | Fusion Score | Confidence | Top Events |")
    append("|---|---|---|---|---|---|")
    for rank, signal in enumerate(bull[:20], 1):
        events = "<br>".join(signal.affected_events[:3]) or "-"
        append(
            f"| {rank} | {_md_escape(signal.category)} | "
            f"{_md_escape(signal.value)} | {signal.fusion_score:+.2f} | "
            f"{int(signal.signal_confidence)}% | {_md_escape(events)} |"
        )

    append("")
    append("## Top 20 Strongest Bearish Signals")
    append("| Rank | Category | Signal | Fusion Score | Confidence | Top Events |")
    append("|---|---|---|---|---|---|")
    for rank, signal in enumerate(bear[:20], 1):
        events = "<br>".join(signal.affected_events[:3]) or "-"
        append(
            f"| {rank} | {_md_escape(signal.category)} | "
            f"{_md_escape(signal.value)} | {signal.fusion_score:+.2f} | "
            f"{int(signal.signal_confidence)}% | {_md_escape(events)} |"
        )

    event_counter: Counter[str] = Counter()
    asset_counter: Counter[str] = Counter()
    alpha_counter: Counter[str] = Counter()
    from aaip.nlp.event_kb import EventKnowledgeBase

    event_kb = EventKnowledgeBase()
    for run in runs:
        signal = run["signal"]
        if signal is not None:
            asset_counter.update(signal.asset)
        result = run["result"]
        if result is None:
            continue
        for mention in result.mentions:
            if mention.matched_event:
                event_counter[mention.matched_event] += 1
    for event, count in event_counter.items():
        kb_event = event_kb.get_event_by_canonical_name(event)
        alpha_counter[kb_event.alpha_type] += count if kb_event else 0

    append("")
    append("## Most Frequently Detected Events")
    append("| Event | Count | Alpha Type |")
    append("|---|---|---|")
    for event, count in event_counter.most_common(20):
        kb_event = event_kb.get_event_by_canonical_name(event)
        append(
            f"| {_md_escape(event)} | {count} | "
            f"{_md_escape(kb_event.alpha_type if kb_event else '-')} |"
        )
    if not event_counter:
        append("| - | 0 | - |")

    append("")
    append("## Most Frequently Detected Assets")
    append("| Asset | Count |")
    append("|---|---|")
    for asset, count in asset_counter.most_common(20):
        append(f"| {_md_escape(asset)} | {count} |")
    if not asset_counter:
        append("| - | 0 |")

    append("")
    append("## Most Frequent Alpha Types")
    append("| Alpha Type | Count |")
    append("|---|---|")
    for alpha_type, count in alpha_counter.most_common():
        append(f"| {_md_escape(alpha_type)} | {count} |")
    if not alpha_counter:
        append("| - | 0 |")

    append("")
    append("## Highest Confidence Signals")
    append("| Rank | Category | Signal | Confidence | Fusion Score | Top Events |")
    append("|---|---|---|---|---|---|")
    for rank, signal in enumerate(high_conf[:20], 1):
        events = "<br>".join(signal.affected_events[:3]) or "-"
        append(
            f"| {rank} | {_md_escape(signal.category)} | "
            f"{_md_escape(signal.value)} | {int(signal.signal_confidence)}% | "
            f"{signal.fusion_score:+.2f} | {_md_escape(events)} |"
        )

    append("")
    append("## Lowest Confidence Signals")
    append("| Rank | Category | Signal | Confidence | Fusion Score | Top Events |")
    append("|---|---|---|---|---|---|")
    for rank, signal in enumerate(low_conf[:20], 1):
        events = "<br>".join(signal.affected_events[:3]) or "-"
        append(
            f"| {rank} | {_md_escape(signal.category)} | "
            f"{_md_escape(signal.value)} | {int(signal.signal_confidence)}% | "
            f"{signal.fusion_score:+.2f} | {_md_escape(events)} |"
        )

    no_extraction = [
        run
        for run in runs
        if run["signal"] is None or not _has_values(run["signal"])
    ]
    append("")
    append("## Documents That Produced No Extraction")
    append("| Doc ID | Title | URL | Error |")
    append("|---|---|---|---|")
    for run in no_extraction:
        error = run["errors"].get("LLM Extraction") or "empty extraction signal"
        append(
            f"| {_md_escape(run['doc'].id)} | {_md_escape(run['doc'].title)} | "
            f"{_md_escape(run['doc'].url)} | {_md_escape(error)} |"
        )
    if not no_extraction:
        append("| - | - | - | - |")

    no_events = [
        run
        for run in runs
        if run["result"] is None
        or not any(mention.matched_event for mention in run["result"].mentions)
    ]
    append("")
    append("## Documents That Produced No Events")
    append("| Doc ID | Title | URL | Reason |")
    append("|---|---|---|---|")
    for run in no_events:
        if run["result"] is None:
            reason = "; ".join(run["errors"].values()) or "no sentiment result"
        else:
            reason = "no canonical event matched above threshold"
        append(
            f"| {_md_escape(run['doc'].id)} | {_md_escape(run['doc'].title)} | "
            f"{_md_escape(run['doc'].url)} | {_md_escape(reason)} |"
        )
    if not no_events:
        append("| - | - | - | - |")

    append("")
    append("## Pipeline Health Metrics")
    append("### Definitions")
    append("- Input: number of records entering the current stage.")
    append("- Output: number of records successfully leaving the current stage.")
    append("- Success Rate: Output / Input x 100%.")
    append("- Avg Time: average processing time per document.")
    append("")
    append("| Pipeline Stage | Input | Output | Success Rate | Avg Time (ms) |")
    append("|---|---:|---:|---:|---:|")
    for stage_name in _STAGE_ORDER:
        stat = stats[stage_name]
        append(
            f"| {stat.name} | {stat.input_count} | {stat.output_count} | "
            f"{_fmt_rate(stat.success_rate)} | {_fmt_ms(stat.avg_ms)} |"
        )

    overall_rate = (
        successful_reports / processed * 100.0 if processed else 0.0
    )
    append("")
    append("### Overall Pipeline Statistics")
    append(f"- **Total documents collected:** {processed}")
    append(f"- **Total documents processed:** {processed}")
    append(f"- **Total successful reports:** {successful_reports}")
    append(f"- **Total failed documents:** {failed_documents}")
    append(f"- **Overall pipeline success rate:** {_fmt_rate(overall_rate)}")
    avg_per_doc = total_doc_ms / processed if processed else 0.0
    append(f"- **Average processing time per document:** {_fmt_ms(avg_per_doc)} ms")
    append(f"- **Total runtime:** {total_runtime_s:.1f} seconds")

    active = [stats[name] for name in _STAGE_ORDER if stats[name].input_count > 0]
    if active:
        weakest = min(active, key=lambda item: (item.success_rate, item.name))
        slowest = max(active, key=lambda item: (item.avg_ms, item.name))
        highest_loss = max(active, key=lambda item: (item.loss, item.name))
    else:
        weakest = slowest = highest_loss = None

    append("")
    append("### Diagnostic Summary")
    append(
        f"- **Weakest stage (lowest success rate):** "
        f"{weakest.name if weakest else 'n/a'}"
    )
    append(
        f"- **Slowest stage (highest average time):** "
        f"{slowest.name if slowest else 'n/a'}"
    )
    append(
        f"- **Stage with highest document loss:** "
        f"{highest_loss.name if highest_loss else 'n/a'}"
    )
    healthy = processed > 0 and all(
        item.success_rate > 95.0 for item in active
    )
    append(
        "Pipeline Status: HEALTHY"
        if healthy
        else "Pipeline Status: NEEDS OPTIMIZATION"
    )

    _QUALITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    _QUALITY_PATH.write_text("\n".join(lines), encoding="utf-8")


async def run(collect_only: bool = False) -> None:
    """Run the full validation or only the collection probe."""
    from dotenv import load_dotenv

    load_dotenv(_PROJECT / ".env")
    _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        filename=str(_LOG_PATH),
        filemode="w",
        format="%(asctime)s | %(levelname)s | %(message)s",
        encoding="utf-8",
    )
    logger = logging.getLogger("aaip.validation")
    logger.info("AAIP end-to-end validation started (%s)", _now_text())

    total_start = time.perf_counter()
    collected, skipped, raw_count, fetch_ms = await _collect_documents(logger)
    connector_stats = StageStats(
        name="Connector",
        input_count=raw_count,
        output_count=len(collected),
    )
    connector_stats.add_time(fetch_ms)
    logger.info(
        "Collection summary: raw=%d collected=%d skipped=%d",
        raw_count,
        len(collected),
        len(skipped),
    )

    if collect_only:
        print("=" * 60)
        print(f"  Raw documents:         {raw_count}")
        print(f"  Collected documents:   {len(collected)}")
        print(f"  Skipped documents:     {len(skipped)}")
        print("=" * 60)
        return

    if not collected:
        logger.error("No documents collected; validation cannot proceed")
        print("No documents collected; validation cannot proceed")
        return

    stats = {name: StageStats(name) for name in _STAGE_ORDER}
    stats["Connector"] = connector_stats

    runs, total_doc_ms = await _process_documents(collected, logger, stats)

    from aaip.nlp.asset_signal_builder import merge_category_signals
    from aaip.nlp.semantic_matcher import SemanticMatcher
    from aaip.reporting import generate_reports

    all_signals = [signal for run in runs for signal in run["signals"]]
    merged = merge_category_signals(all_signals) if all_signals else []

    documents = [run["doc"] for run in runs]
    signals = [run["signal"] for run in runs]
    results = [run["result"] for run in runs]
    matches = [run["matches"] for run in runs]
    finbert_models = sorted(
        {
            mention.model
            for run in runs
            if run["result"] is not None
            for mention in run["result"].mentions
        }
    )

    report_input = sum(
        1
        for run in runs
        if run["signal"] is not None and run["result"] is not None
    )
    report_ok = 0
    report_ms = 0.0
    try:
        report_start = time.perf_counter()
        _BUILD_DIR.mkdir(parents=True, exist_ok=True)
        generate_reports(
            documents,
            signals,
            results,
            _BUILD_DIR,
            matches=matches,
            finbert_models=finbert_models,
            semantic_model=SemanticMatcher().model_name,
        )
        (_BUILD_DIR / "aaip_report.md").replace(_WEEKLY_MD)
        (_BUILD_DIR / "aaip_report.html").replace(_WEEKLY_HTML)
        report_ms = (time.perf_counter() - report_start) * 1000
        report_ok = report_input
        print(f"Weekly report written to: {_WEEKLY_MD}")
        print(f"Weekly report written to: {_WEEKLY_HTML}")
    except Exception as exc:
        report_ms = (time.perf_counter() - report_start) * 1000
        logger.error(
            "doc_id=all | stage=Report Generation | error=%s",
            exc,
        )
        print(f"Report generation failed: {exc}", flush=True)
    finally:
        if (
            _BUILD_DIR.is_dir()
            and _BUILD_DIR.resolve().parent == _REPORTS_DIR.resolve()
            and _BUILD_DIR.name == ".weekly_report_build"
        ):
            shutil.rmtree(_BUILD_DIR)

    report_stat = stats["Report Generation"]
    report_stat.input_count = report_input
    report_stat.output_count = report_ok
    report_stat.add_time(report_ms)

    failed_documents = sum(
        1
        for run in runs
        if run["errors"]
        or run["signal"] is None
        or not _has_values(run["signal"])
        or run["result"] is None
    )
    total_runtime = time.perf_counter() - total_start
    _write_quality_check(
        runs,
        merged,
        stats,
        processed=len(collected),
        successful_reports=report_ok,
        failed_documents=failed_documents,
        total_doc_ms=total_doc_ms,
        total_runtime_s=total_runtime,
    )
    print(f"Quality check written to: {_QUALITY_PATH}")

    logger.info(
        "AAIP validation finished: collected=%d successful_reports=%d "
        "failed_documents=%d total_runtime=%.1fs",
        len(collected),
        report_ok,
        failed_documents,
        total_runtime,
    )

    print("=" * 60)
    print(f"  Raw documents:            {raw_count}")
    print(f"  Collected documents:      {len(collected)}")
    print(f"  Processed documents:      {len(collected)}")
    print(f"  Skipped documents:        {len(skipped)}")
    print(f"  Failed documents:         {failed_documents}")
    print(f"  Successful reports:       {report_ok}")
    print(f"  Total runtime:            {total_runtime:.1f}s")
    print("=" * 60)


def main() -> None:
    collect_only = "--collect-only" in sys.argv
    asyncio.run(run(collect_only=collect_only))


if __name__ == "__main__":
    main()

"""Generate self-contained Markdown and HTML investment research reports."""

from __future__ import annotations

import html
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..domain.models import (
    CategorySignal,
    Document,
    InvestmentSignal,
    TargetedSentimentResult,
)
from ..nlp.asset_signal_builder import CategorySignalBuilder, merge_category_signals

_LOCAL_TZ = timezone(timedelta(hours=8))
_ALPHA_SUFFIX = " Alpha"
_MAX_SUMMARY_EVENTS = 3


@dataclass(frozen=True)
class MentionDetail:
    """One mention's event-pipeline detail for the report."""

    matched_text: str
    category: str
    context_window: str
    matches: tuple[dict[str, Any], ...]
    matched_event: str | None
    matched_alias: str | None
    semantic_similarity: float | None
    rule_score: float
    finbert_score: float
    final_score: float


@dataclass(frozen=True)
class ArticleDetail:
    """One article's full event-pipeline detail for the report."""

    index: int
    title: str
    source: str
    url: str
    language: str
    extraction: tuple[tuple[str, str], ...]
    mentions: tuple[MentionDetail, ...]


@dataclass(frozen=True)
class ReportData:
    """Normalized data shared by the Markdown and HTML renderers."""

    generated: str
    signals: list[CategorySignal]
    article_count: int
    extraction_success: int
    pipeline_success: int
    finbert_models: list[str]
    semantic_model: str
    article_details: list[ArticleDetail]


def generate_reports(  # noqa: PLR0913
    documents: list[Document],
    signals: list[InvestmentSignal | None],
    results: list[TargetedSentimentResult | None],
    out_dir: str | Path,
    builder: CategorySignalBuilder | None = None,
    matches: list[list[list[dict[str, Any]]]] | None = None,
    finbert_models: list[str] | None = None,
    semantic_model: str = "intfloat/multilingual-e5-small",
) -> tuple[Path, Path]:
    """Build asset signals and write ``aaip_report.md`` plus ``aaip_report.html``."""
    builder = builder or CategorySignalBuilder()
    data = _collect_report_data(
        documents,
        signals,
        results,
        builder,
        matches,
        finbert_models,
        semantic_model,
    )
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    markdown_path = directory / "aaip_report.md"
    html_path = directory / "aaip_report.html"
    markdown_path.write_text(_render_markdown(data), encoding="utf-8")
    html_path.write_text(_render_html(data), encoding="utf-8")
    return markdown_path, html_path


def _collect_report_data(  # noqa: PLR0913
    documents: list[Document],
    signals: list[InvestmentSignal | None],
    results: list[TargetedSentimentResult | None],
    builder: CategorySignalBuilder,
    matches: list[list[list[dict[str, Any]]]] | None = None,
    finbert_models: list[str] | None = None,
    semantic_model: str = "intfloat/multilingual-e5-small",
) -> ReportData:
    per_document_signals: list[CategorySignal] = []
    article_details: list[ArticleDetail] = []
    document_matches = matches or []
    for index, (doc, signal, result) in enumerate(
        zip(
        documents,
        signals,
        results,
        strict=True,
        ),
        start=1,
    ):
        if signal is None or result is None:
            continue
        category_signals = builder.build(doc, signal, result)
        per_document_signals.extend(category_signals)
        mention_matches = (
            document_matches[index - 1]
            if index - 1 < len(document_matches)
            else []
        )
        mentions = tuple(
            MentionDetail(
                matched_text=mention.matched_text,
                category=mention.category,
                context_window=mention.context_window,
                matches=(
                    tuple(mention_matches[pos])
                    if pos < len(mention_matches)
                    else ()
                ),
                matched_event=mention.matched_event,
                matched_alias=mention.matched_alias,
                semantic_similarity=mention.semantic_similarity,
                rule_score=mention.rule_score,
                finbert_score=mention.sentiment_score,
                final_score=mention.final_score,
            )
            for pos, mention in enumerate(result.mentions)
        )
        article_details.append(
            ArticleDetail(
                index=index,
                title=doc.title or "(no title)",
                source=doc.source or "unknown",
                url=doc.url or "",
                language=doc.language or "unknown",
                extraction=tuple(
                    (category, "\u3001".join(values))
                    for category, values in signal.model_dump().items()
                    if values
                ),
                mentions=mentions,
            )
        )
    return ReportData(
        generated=_now_text(),
        signals=merge_category_signals(per_document_signals),
        article_count=len(documents),
        extraction_success=sum(1 for item in signals if item is not None),
        pipeline_success=sum(1 for item in results if item is not None),
        finbert_models=list(finbert_models or []),
        semantic_model=semantic_model,
        article_details=article_details,
    )


def _render_markdown(data: ReportData) -> str:  # noqa: PLR0912, PLR0915
    lines: list[str] = []
    append = lines.append
    append("# AAIP Investment Research Report\n")
    append(f"**Generated:** {data.generated}\n")
    append("---\n")

    append("## 1. Executive Summary\n")
    append(
        "| Category | Signal | Fusion Score | Signal Confidence | "
        "Top 3 Events | Alpha Exposure |"
    )
    append("|---|---|---|---|---|---|")
    for signal in data.signals:
        append(
            f"| {signal.category} | {signal.value} | "
            f"{signal.signal_label} | "
            f"{_fmt_score(signal.fusion_score)} | "
            f"{int(signal.signal_confidence)}% | "
            f"{_top_events_text(signal)} | "
            f"{_alpha_exposure_text(signal)} |"
        )

    append("\n## 2. Contribution Analysis\n")
    for signal in data.signals:
        contributions = sorted(
            signal.event_contributions,
            key=lambda item: abs(item.contribution_weight),
            reverse=True,
        )
        append(f"### {signal.category}: {signal.value}\n")
        append(
            "| Canonical Event | Contribution Weight | Rule Score | "
            "FinBERT Score | Fusion Score | Semantic Similarity | "
            "Matched Alias |"
        )
        append("|---|---|---|---|---|---|---|")
        for contribution in contributions:
            append(
                f"| {contribution.event} | "
                f"{_fmt_score(contribution.contribution_weight)} | "
                f"{_fmt_score(contribution.rule_score)} | "
                f"{_fmt_score(contribution.finbert_score)} | "
                f"{_fmt_score(contribution.fusion_score)} | "
                f"{_fmt_optional(contribution.semantic_similarity)} | "
                f"{contribution.matched_alias or '-'} |"
            )
        append("\n**Sentence Windows:**\n")
        for index, contribution in enumerate(contributions, 1):
            append(
                f"{index}. **{contribution.event}:** "
                f"`{contribution.sentence_window}`"
            )
        append("")

    append("\n## 3. Article-Level Analysis\n")
    append(f"- **Articles:** {data.article_count}")
    append(
        f"- **Extraction success:** "
        f"{data.extraction_success}/{data.article_count}"
    )
    append(
        f"- **Event pipeline success:** "
        f"{data.pipeline_success}/{data.article_count}"
    )
    for model in sorted(data.finbert_models):
        append(f"- **FinBERT model:** `{model}`")
    append(f"- **Semantic model:** `{data.semantic_model}`")

    for article in data.article_details:
        append(f"\n### Article {article.index}: {article.title}\n")
        append(f"- **Title:** {article.title}")
        append(f"- **Source:** {article.source}")
        append(f"- **URL:** {article.url or '-'}")
        append(f"- **Language:** {article.language}")
        append("\n**Extraction:**\n")
        if article.extraction:
            for category, values in article.extraction:
                append(f"{category}\uFF1A{values}")
        else:
            append("-")
        append("")
        for index, mention in enumerate(article.mentions, 1):
            append("")
            append(
                f"#### Mention {index}: {mention.matched_text} "
                f"({mention.category})\n"
            )
            append(
                f"**Sentence Window:**\n\n> {mention.context_window}"
            )
            append("\n**Top-3 Semantic Matches:**\n")
            append("| rank | canonical_event | matched_alias | similarity |")
            append("|---|---|---|---|")
            if mention.matches:
                for rank, match in enumerate(mention.matches[:3], 1):
                    append(
                        f"| {rank} | "
                        f"{match.get('canonical_event', '-')} | "
                        f"{match.get('matched_alias', '-')} | "
                        f"{match.get('similarity', '-')} |"
                    )
            else:
                append("| - | - | - | - |")
            append(
                f"\n**Chosen Canonical Event:** "
                f"{mention.matched_event or '-'}\n"
            )
            append(f"- **Matched Alias:** {mention.matched_alias or '-'}")
            append(
                f"- **Semantic Similarity:** "
                f"{_fmt_optional(mention.semantic_similarity)}"
            )
            append(f"- **Rule Score:** {_fmt_score(mention.rule_score)}")
            append(f"- **FinBERT Score:** {_fmt_score(mention.finbert_score)}")
            append(f"- **Final Score:** {_fmt_score(mention.final_score)}")

    append("\n---\n")
    append("**Methodology:**")
    append(
        "- Per-event fusion: `final_score = 0.6 * FinBERT + 0.4 * Rule`."
    )
    append(
        "- Asset fusion aggregates event contribution weights; contribution "
        "weights sum to the asset fusion score."
    )
    append(
        "- Signal confidence combines semantic similarity, FinBERT "
        "confidence, and event consistency (0-100%)."
    )
    return "\n".join(lines)


def _render_html(data: ReportData) -> str:  # noqa: PLR0915
    sections: list[str] = []
    append = sections.append

    append("<h1>AAIP Investment Research Report</h1>")
    append(f"<p><strong>Generated:</strong> {html.escape(data.generated)}</p>")

    append("<h2>1. Executive Summary</h2>")
    append("<table>")
    append(
        "<tr><th>Category</th><th>Signal</th><th>Fusion Score</th>"
        "<th>Signal Confidence</th><th>Top 3 Events</th>"
        "<th>Alpha Exposure</th></tr>"
    )
    for signal in data.signals:
        append(
            "<tr>"
            f"<td>{html.escape(signal.category)}</td>"
            f"<td>{html.escape(signal.value)}</td>"
            f"<td>{html.escape(signal.signal_label)}</td>"
            f"<td>{_fmt_score(signal.fusion_score)}</td>"
            f"<td>{int(signal.signal_confidence)}%</td>"
            f"<td>{_top_events_html(signal)}</td>"
            f"<td>{_alpha_exposure_html(signal)}</td>"
            "</tr>"
        )
    append("</table>")

    append("<h2>2. Contribution Analysis</h2>")
    for signal in data.signals:
        contributions = sorted(
            signal.event_contributions,
            key=lambda item: abs(item.contribution_weight),
            reverse=True,
        )
        append(
            f"<h3>{html.escape(signal.category)}: "
            f"{html.escape(signal.value)}</h3>"
        )
        append("<table>")
        append(
            "<tr><th>Canonical Event</th><th>Contribution Weight</th>"
            "<th>Rule Score</th><th>FinBERT Score</th><th>Fusion Score</th>"
            "<th>Semantic Similarity</th><th>Matched Alias</th></tr>"
        )
        for contribution in contributions:
            append(
                "<tr>"
                f"<td>{html.escape(contribution.event)}</td>"
                f"<td>{_fmt_score(contribution.contribution_weight)}</td>"
                f"<td>{_fmt_score(contribution.rule_score)}</td>"
                f"<td>{_fmt_score(contribution.finbert_score)}</td>"
                f"<td>{_fmt_score(contribution.fusion_score)}</td>"
                f"<td>{_fmt_optional(contribution.semantic_similarity)}</td>"
                f"<td>{html.escape(contribution.matched_alias or '-')}</td>"
                "</tr>"
            )
        append("</table>")
        append("<p><strong>Sentence Windows:</strong></p>")
        append("<ol>")
        for contribution in contributions:
            append(
                "<li>"
                f"<strong>{html.escape(contribution.event)}:</strong> "
                f"<code>{html.escape(contribution.sentence_window)}</code>"
                "</li>"
            )
        append("</ol>")

    append("<h2>3. Article-Level Analysis</h2>")
    append("<ul>")
    append(f"<li>Articles: {data.article_count}</li>")
    append(
        f"<li>Extraction success: "
        f"{data.extraction_success}/{data.article_count}</li>"
    )
    append(
        f"<li>Event pipeline success: "
        f"{data.pipeline_success}/{data.article_count}</li>"
    )
    for model in sorted(data.finbert_models):
        append(f"<li>FinBERT model: {html.escape(model)}</li>")
    append(f"<li>Semantic model: {html.escape(data.semantic_model)}</li>")
    append("</ul>")

    for article in data.article_details:
        append(
            f"<h3>Article {article.index}: {html.escape(article.title)}</h3>"
        )
        append("<ul>")
        append(f"<li>Title: {html.escape(article.title)}</li>")
        append(f"<li>Source: {html.escape(article.source)}</li>")
        append(f"<li>URL: {html.escape(article.url or '-')}</li>")
        append(f"<li>Language: {html.escape(article.language)}</li>")
        append("</ul>")
        append("<p><strong>Extraction:</strong></p>")
        if article.extraction:
            append(
                "<p>"
                + "<br>".join(
                    f"{html.escape(category)}\uFF1A{html.escape(values)}"
                    for category, values in article.extraction
                )
                + "</p>"
            )
        else:
            append("<p>-</p>")
        for index, mention in enumerate(article.mentions, 1):
            append(
                f"<h4>Mention {index}: {html.escape(mention.matched_text)} "
                f"({html.escape(mention.category)})</h4>"
            )
            append(
                "<p><strong>Sentence Window:</strong> "
                f"<code>{html.escape(mention.context_window)}</code></p>"
            )
            append("<p><strong>Top-3 Semantic Matches:</strong></p>")
            append("<table>")
            append(
                "<tr><th>rank</th><th>canonical_event</th>"
                "<th>matched_alias</th><th>similarity</th></tr>"
            )
            if mention.matches:
                for rank, match in enumerate(mention.matches[:3], 1):
                    append(
                        "<tr>"
                        f"<td>{rank}</td>"
                        f"<td>{html.escape(str(match.get('canonical_event', '-')))}</td>"
                        f"<td>{html.escape(str(match.get('matched_alias', '-')))}</td>"
                        f"<td>{match.get('similarity', '-')}</td>"
                        "</tr>"
                    )
            else:
                append("<tr><td>-</td><td>-</td><td>-</td><td>-</td></tr>")
            append("</table>")
            append(
                "<p><strong>Chosen Canonical Event:</strong> "
                f"{html.escape(mention.matched_event or '-')}</p>"
            )
            append("<ul>")
            append(
                f"<li>Matched Alias: {html.escape(mention.matched_alias or '-')}</li>"
            )
            append(
                "<li>Semantic Similarity: "
                f"{_fmt_optional(mention.semantic_similarity)}</li>"
            )
            append(f"<li>Rule Score: {_fmt_score(mention.rule_score)}</li>")
            append(
                f"<li>FinBERT Score: {_fmt_score(mention.finbert_score)}</li>"
            )
            append(f"<li>Final Score: {_fmt_score(mention.final_score)}</li>")
            append("</ul>")

    append("<p><strong>Methodology:</strong></p>")
    append("<ul>")
    append("<li>Per-event fusion: <code>final_score = 0.6 * FinBERT + 0.4 * Rule</code>.</li>")
    append(
        "<li>Asset fusion aggregates event contribution weights; contribution "
        "weights sum to the asset fusion score.</li>"
    )
    append(
        "<li>Signal confidence combines semantic similarity, FinBERT "
        "confidence, and event consistency (0-100%).</li>"
    )
    append("</ul>")

    body = "\n".join(sections)
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<title>AAIP Investment Research Report</title>\n"
        "<style>\n"
        "body{font-family:Segoe UI,Arial,sans-serif;margin:32px auto;"
        "max-width:1100px;color:#1a1a1a;line-height:1.5}\n"
        "h1{border-bottom:2px solid #333;padding-bottom:8px}\n"
        "h2{margin-top:36px}\n"
        "h3{margin-top:24px}\n"
        "table{border-collapse:collapse;width:100%;margin:12px 0}\n"
        "th,td{border:1px solid #bbb;padding:6px 8px;text-align:left;"
        "vertical-align:top}\n"
        "th{background:#f2f2f2}\n"
        "code{background:#f6f6f6;padding:2px 4px;border-radius:3px;"
        "font-size:90%}\n"
        "</style>\n</head>\n<body>\n"
        f"{body}\n"
        "</body>\n</html>\n"
    )


def _top_events_text(signal: CategorySignal) -> str:
    events = signal.affected_events[:_MAX_SUMMARY_EVENTS]
    return "<br>".join(f"\u2022 {event}" for event in events) if events else "-"


def _top_events_html(signal: CategorySignal) -> str:
    events = signal.affected_events[:_MAX_SUMMARY_EVENTS]
    return "<br>".join(f"\u2022 {html.escape(event)}" for event in events) or "-"


def _alpha_exposure_text(signal: CategorySignal) -> str:
    items = [
        f"{_alpha_short(item.alpha_type)} ({_fmt_score(item.contribution_weight)})"
        for item in signal.alpha_exposure
    ]
    return "<br>".join(items) if items else "-"


def _alpha_exposure_html(signal: CategorySignal) -> str:
    items = [
        f"{html.escape(_alpha_short(item.alpha_type))} "
        f"({_fmt_score(item.contribution_weight)})"
        for item in signal.alpha_exposure
    ]
    return "<br>".join(items) if items else "-"


def _alpha_short(alpha_type: str) -> str:
    if alpha_type.endswith(_ALPHA_SUFFIX):
        return alpha_type[: -len(_ALPHA_SUFFIX)]
    return alpha_type


def _fmt_score(value: float) -> str:
    return f"{value:+.2f}"


def _fmt_optional(value: float | None) -> str:
    return _fmt_score(value) if value is not None else "-"


def _now_text() -> str:
    utc = datetime.now(timezone.utc).strftime(  # noqa: UP017
        "%Y-%m-%d %H:%M:%S UTC"
    )
    local = datetime.now(_LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S")
    return f"{local} (Asia/Shanghai), {utc}"

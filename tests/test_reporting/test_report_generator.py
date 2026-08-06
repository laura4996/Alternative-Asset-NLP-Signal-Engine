"""Tests for the Markdown and HTML research report writers."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from aaip.domain.models import (
    Document,
    DocumentOverallSentiment,
    InvestmentSignal,
    MentionSentiment,
    Recommendation,
    SentimentInsightSummary,
    SentimentLabel,
    TargetedSentimentResult,
)
from aaip.reporting.report_generator import generate_reports


def _sentiment_result() -> TargetedSentimentResult:
    bond_mention = MentionSentiment(
        matched_text="债券",
        normalized_value="债券",
        category="asset",
        context_window="评级下调引发市场担忧。",
        sentiment_label=SentimentLabel.NEGATIVE,
        sentiment_score=-0.85,
        confidence=0.9,
        model="fake/finbert",
        matched_event="评级下调",
        matched_alias="评级遭下调",
        semantic_similarity=0.91,
        rule_score=-0.9,
        rule_polarity="Negative",
        final_score=-0.87,
    )
    region_mention = MentionSentiment(
        matched_text="华东",
        normalized_value="华东",
        category="region",
        context_window="区域政策支持力度加大。",
        sentiment_label=SentimentLabel.POSITIVE,
        sentiment_score=0.6,
        confidence=0.9,
        model="fake/finbert",
        matched_event="政策支持",
        matched_alias="财政补贴",
        semantic_similarity=0.95,
        rule_score=0.8,
        rule_polarity="Positive",
        final_score=0.68,
    )
    return TargetedSentimentResult(
        mentions=[bond_mention, region_mention],
        document_overall=DocumentOverallSentiment(
            weighted_score=-0.87,
            label=SentimentLabel.NEGATIVE,
        ),
        insight_summary=SentimentInsightSummary(
            key_negative_driver="债券",
            recommendation=Recommendation.BEARISH,
        ),
    )


def test_generate_reports_writes_markdown_and_html(
    tmp_path: Path,
) -> None:
    doc = Document(
        title="Bond market risk rises",
        source="test:news",
        published_at=datetime(
            2026, 8, 5, 10, 0, tzinfo=timezone.utc  # noqa: UP017
        ),
        language="en",
    )
    signal = InvestmentSignal(asset=["债券"], region=["华东"])

    markdown_path, html_path = generate_reports(
        [doc],
        [signal],
        [_sentiment_result()],
        tmp_path,
        matches=[
            [
                [
                    {
                        "canonical_event": "评级下调",
                        "matched_alias": "评级遭下调",
                        "similarity": 0.91,
                    }
                ],
                [
                    {
                        "canonical_event": "政策支持",
                        "matched_alias": "财政补贴",
                        "similarity": 0.95,
                    }
                ]
            ]
        ],
        finbert_models=["fake/finbert"],
    )

    assert markdown_path.exists()
    assert html_path.exists()
    markdown = markdown_path.read_text(encoding="utf-8")
    html = html_path.read_text(encoding="utf-8")

    assert "AAIP Investment Research Report" in markdown
    assert "AAIP Investment Research Report" in html
    assert "1. Executive Summary" in markdown
    assert "<h2>1. Executive Summary</h2>" in html
    assert "2. Asset Analysis" not in markdown
    assert "<h2>2. Asset Analysis</h2>" not in html
    assert "3. Article-Level Analysis" in markdown
    assert "<h2>3. Article-Level Analysis</h2>" in html
    assert "3. Related News" not in markdown
    assert "<h2>3. Related News</h2>" not in html
    assert "债券" in markdown
    assert "债券" in html
    assert "华东" in markdown
    assert "华东" in html
    assert "region" in markdown
    assert "region" in html
    assert "asset" in markdown
    assert "asset" in html
    assert "评级下调" in markdown
    assert "评级下调" in html
    assert "Credit (-0.87)" in markdown
    assert "Credit (-0.87)" in html
    assert "Bond market risk rises" in markdown
    assert "Bond market risk rises" in html
    assert "Extraction success:** 1/1" in markdown
    assert "Extraction success: 1/1" in html
    assert "fake/finbert" in markdown
    assert "fake/finbert" in html
    assert "Bond market risk rises" in markdown
    assert "评级遭下调" in markdown
    assert "Final Score" in markdown
    assert "Final Score" in html
    assert "region\uFF1A华东" in markdown
    assert "region\uFF1A华东" in html
    assert "asset\uFF1A债券" in markdown
    assert "```json" not in markdown
    assert "<!DOCTYPE html>" in html

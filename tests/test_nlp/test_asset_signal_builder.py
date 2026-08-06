"""Tests for the asset signal builder."""

from __future__ import annotations

from pathlib import Path

import pytest

from aaip.domain.models import (
    AlphaExposure,
    CategorySignal,
    Document,
    DocumentOverallSentiment,
    EventContribution,
    InvestmentSignal,
    MentionSentiment,
    Recommendation,
    SentimentInsightSummary,
    SentimentLabel,
    TargetedSentimentResult,
)
from aaip.nlp.asset_signal_builder import (
    CategorySignalBuilder,
    merge_category_signals,
)
from aaip.nlp.event_kb import EventKnowledgeBase

_MAX_CONFIDENCE = 100
_BOND_CONFIDENCE = 90
_REITS_CONFIDENCE = 94
_MERGED_CONFIDENCE = 84
_DEFAULT_EVENT_FUSION = -0.5
_DOWNGRADE_EVENT_FUSION = -0.8


@pytest.fixture
def event_kb(tmp_path: Path) -> EventKnowledgeBase:
    path = tmp_path / "events.csv"
    path.write_text(
        "event_id,canonical_name,polarity,score,alpha_type,aliases\n"
        '1,评级下调,Negative,-0.9,Credit Alpha,"评级下调"\n'
        '2,违约,Negative,-1.0,Credit Alpha,"违约"\n'
        '3,政策支持,Positive,0.8,Policy Alpha,"政策支持"\n',
        encoding="utf-8",
    )
    return EventKnowledgeBase(path)


def _mention(  # noqa: PLR0913
    asset: str,
    event: str,
    finbert_score: float,
    rule_score: float,
    final_score: float,
    similarity: float,
    confidence: float,
    window: str,
    alias: str,
    category: str = "asset",
) -> MentionSentiment:
    return MentionSentiment(
        matched_text=asset,
        normalized_value=asset,
        category=category,
        context_window=window,
        sentiment_label=SentimentLabel.NEUTRAL,
        sentiment_score=finbert_score,
        confidence=confidence,
        model="fake/finbert",
        matched_event=event,
        matched_alias=alias,
        semantic_similarity=similarity,
        rule_score=rule_score,
        rule_polarity="Negative",
        final_score=final_score,
    )


def test_build_creates_one_signal_per_asset(event_kb: EventKnowledgeBase) -> None:
    doc = Document(title="Test", content="Article body", language="zh")
    signal = InvestmentSignal(asset=["债券", "REITs"])
    result = TargetedSentimentResult(
        mentions=[
            _mention("债券", "评级下调", -0.85, -0.9, -0.87, 0.91, 0.9, "w1", "评级遭下调"),
            _mention("债券", "违约", -0.7, -1.0, -0.82, 0.88, 0.85, "w2", "债务违约"),
            _mention("债券", "评级下调", -0.5, -0.9, -0.74, 0.9, 0.8, "w3", "信用评级下调"),
            _mention("REITs", "政策支持", 0.6, 0.8, 0.68, 0.95, 0.9, "w4", "财政补贴"),
        ],
        document_overall=DocumentOverallSentiment(
            weighted_score=0.0,
            label=SentimentLabel.NEUTRAL,
        ),
        insight_summary=SentimentInsightSummary(
            recommendation=Recommendation.NEUTRAL
        ),
    )
    builder = CategorySignalBuilder(event_kb)

    signals = builder.build(doc, signal, result)

    assert [item.category for item in signals] == ["asset", "asset"]
    assert [item.value for item in signals] == ["债券", "REITs"]
    bond = signals[0]
    assert bond.category == "asset"
    assert bond.value == "债券"
    assert bond.affected_events == ["违约", "评级下调"]
    assert bond.alpha_types == ["Credit Alpha"]
    assert bond.signal_label == "Bearish"
    assert sum(item.contribution_weight for item in bond.event_contributions) == (
        bond.fusion_score
    )
    assert abs(bond.event_contributions[0].contribution_weight) >= abs(
        bond.event_contributions[1].contribution_weight
    )
    assert bond.alpha_exposure == [
        AlphaExposure(
            alpha_type="Credit Alpha",
            contribution_weight=bond.fusion_score,
        )
    ]
    assert 0 <= bond.signal_confidence <= _MAX_CONFIDENCE
    assert bond.signal_confidence == _BOND_CONFIDENCE

    reits = signals[1]
    assert reits.category == "asset"
    assert reits.value == "REITs"
    assert reits.affected_events == ["政策支持"]
    assert reits.alpha_types == ["Policy Alpha"]
    assert reits.signal_label == "Bullish"
    assert reits.signal_confidence == _REITS_CONFIDENCE


def test_build_creates_signals_for_every_category(
    event_kb: EventKnowledgeBase,
) -> None:
    doc = Document(title="Test", content="Article body", language="zh")
    signal = InvestmentSignal(
        region=["华东"],
        industry=["金融"],
        asset=["债券"],
        entity=["央企"],
        keywords=["专项债"],
    )
    result = TargetedSentimentResult(
        mentions=[
            _mention(
                "华东",
                "政策支持",
                0.6,
                0.8,
                0.68,
                0.95,
                0.9,
                "w-region",
                "财政补贴",
                category="region",
            ),
            _mention(
                "金融",
                "发债",
                0.4,
                0.3,
                0.36,
                0.9,
                0.85,
                "w-industry",
                "债券发行",
                category="industry",
            ),
            _mention(
                "债券",
                "评级下调",
                -0.85,
                -0.9,
                -0.87,
                0.91,
                0.9,
                "w-asset",
                "评级遭下调",
                category="asset",
            ),
            _mention(
                "央企",
                "审批通过",
                0.7,
                0.8,
                0.74,
                0.93,
                0.9,
                "w-entity",
                "获批",
                category="entity",
            ),
            _mention(
                "专项债",
                "政策支持",
                0.8,
                0.8,
                0.8,
                0.96,
                0.92,
                "w-keywords",
                "政策红利",
                category="keywords",
            ),
        ],
        document_overall=DocumentOverallSentiment(
            weighted_score=0.0,
            label=SentimentLabel.NEUTRAL,
        ),
        insight_summary=SentimentInsightSummary(
            recommendation=Recommendation.NEUTRAL
        ),
    )

    signals = CategorySignalBuilder(event_kb).build(doc, signal, result)

    assert [(item.category, item.value) for item in signals] == [
        ("region", "华东"),
        ("industry", "金融"),
        ("asset", "债券"),
        ("entity", "央企"),
        ("keywords", "专项债"),
    ]
    assert [item.affected_events for item in signals] == [
        ["政策支持"],
        ["发债"],
        ["评级下调"],
        ["审批通过"],
        ["政策支持"],
    ]


def test_build_without_matched_events_returns_neutral_signal(
    event_kb: EventKnowledgeBase,
) -> None:
    doc = Document(title="Test", content="Article body", language="zh")
    signal = InvestmentSignal(asset=["债券"])
    result = TargetedSentimentResult(
        mentions=[
            _mention("债券", "", 0.2, 0.0, 0.2, 0.8, 0.7, "w1", "")
        ],
        document_overall=DocumentOverallSentiment(
            weighted_score=0.0,
            label=SentimentLabel.NEUTRAL,
        ),
        insight_summary=SentimentInsightSummary(
            recommendation=Recommendation.NEUTRAL
        ),
    )

    asset_signal = CategorySignalBuilder(event_kb).build(doc, signal, result)[0]

    assert asset_signal.affected_events == []
    assert asset_signal.alpha_types == []
    assert asset_signal.fusion_score == 0.0
    assert asset_signal.signal_confidence == 0
    assert asset_signal.signal_label == "Neutral"


def test_merge_category_signals_combines_documents() -> None:
    first = CategorySignal(
        category="asset",
        value="债券",
        fusion_score=-0.7143,
        affected_events=["评级下调", "违约"],
        alpha_types=["Credit Alpha"],
        alpha_exposure=[
            AlphaExposure(
                alpha_type="Credit Alpha",
                contribution_weight=-0.7143,
            )
        ],
        event_contributions=[
            EventContribution(
                event="评级下调",
                rule_score=-0.9,
                finbert_score=-0.85,
                fusion_score=-0.8,
                contribution_weight=-0.4571,
                semantic_similarity=0.91,
                matched_alias="评级遭下调",
                sentence_window="w1",
            ),
            EventContribution(
                event="违约",
                rule_score=-1.0,
                finbert_score=-0.7,
                fusion_score=-0.6,
                contribution_weight=-0.2571,
                semantic_similarity=0.88,
                matched_alias="债务违约",
                sentence_window="w2",
            ),
        ],
        signal_confidence=88,
        signal_label="Bearish",
    )
    second = CategorySignal(
        category="asset",
        value="债券",
        fusion_score=-0.4,
        affected_events=["违约"],
        alpha_types=["Credit Alpha"],
        alpha_exposure=[
            AlphaExposure(
                alpha_type="Credit Alpha",
                contribution_weight=-0.4,
            )
        ],
        event_contributions=[
            EventContribution(
                event="违约",
                rule_score=-1.0,
                finbert_score=-0.5,
                fusion_score=-0.4,
                contribution_weight=-0.4,
                semantic_similarity=0.9,
                matched_alias="债券违约",
                sentence_window="w3",
            )
        ],
        signal_confidence=80,
        signal_label="Bearish",
    )

    merged = merge_category_signals([first, second])

    assert len(merged) == 1
    bond = merged[0]
    assert bond.category == "asset"
    assert bond.value == "债券"
    assert bond.affected_events == ["评级下调", "违约"]
    assert sum(item.contribution_weight for item in bond.event_contributions) == (
        bond.fusion_score
    )
    assert bond.signal_confidence == _MERGED_CONFIDENCE
    by_event = {item.event: item for item in bond.event_contributions}
    assert by_event["违约"].fusion_score == _DEFAULT_EVENT_FUSION
    assert by_event["评级下调"].fusion_score == _DOWNGRADE_EVENT_FUSION

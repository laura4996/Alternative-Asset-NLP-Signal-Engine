"""Tests for targeted FinBERT sentiment analysis."""

from __future__ import annotations

from typing import Any

from aaip.domain.models import Document, InvestmentSignal, SentimentLabel
from aaip.nlp.rule_scorer import RuleScore
from aaip.nlp.targeted_sentiment import (
    CHINESE_MODEL,
    ENGLISH_MODEL,
    FinBERTPrediction,
    analyze,
    build_context_window,
    model_for_language,
    split_sentences,
)
from tests.fakes import FakeFinBERT

_EXPECTED_ENTITY_AGGREGATIONS = 3
_EXPECTED_WEIGHTED_SCORE = 0.5667
_FINBERT_SCORE = 0.5
_RULE_SCORE = 0.8
_MATCHED_SIMILARITY = 0.9
_FUSED_SCORE = round(0.6 * _FINBERT_SCORE + 0.4 * _RULE_SCORE, 4)
_FUSED_WITHOUT_RULE = round(0.6 * _FINBERT_SCORE, 4)


class _FakeMatcher:
    def __init__(self, matches: list[dict[str, Any]] | None = None) -> None:
        self.matches = list(matches or [])

    def match(self, _text: str) -> list[dict[str, Any]]:
        return self.matches


class _FakeScorer:
    def __init__(self, result: RuleScore | None = None) -> None:
        self.result = result

    def score(self, _top_match: dict[str, Any] | None) -> RuleScore | None:
        return self.result


def test_split_sentences_handles_chinese_and_english() -> None:
    text = "人民币结算上线。这将加速贸易。The U.S. market rose. It fell."

    assert split_sentences(text) == [
        "人民币结算上线。",
        "这将加速贸易。",
        "The U.S. market rose.",
        "It fell.",
    ]


def test_split_sentences_keeps_closing_quotes_with_their_sentence() -> None:
    chinese = "他说\uFF1A“项目已经落地。”市场反应积极。"
    english = 'The firm said. "Profits rose." Markets agreed.'

    assert split_sentences(chinese) == ["他说\uFF1A“项目已经落地。”", "市场反应积极。"]
    assert split_sentences(english) == [
        "The firm said.",
        '"Profits rose."',
        "Markets agreed.",
    ]


def test_build_context_window_respects_boundaries() -> None:
    sentences = ["a", "b", "c", "d", "e"]

    assert build_context_window(sentences, 0) == "a b"
    assert build_context_window(sentences, 2) == "b c d"
    assert build_context_window(sentences, 4) == "d e"


def test_analyze_creates_one_record_per_signal_and_aggregates() -> None:
    doc = Document(
        content="PPP funding grew. REITs rose sharply. Risks remain high.",
        language="en",
    )
    signal = InvestmentSignal(asset=["PPP", "REITs"], industry=["金融"])
    finbert = FakeFinBERT(
        [
            FinBERTPrediction(SentimentLabel.POSITIVE, 0.8, 0.8),
            FinBERTPrediction(SentimentLabel.POSITIVE, 0.9, 0.9),
            FinBERTPrediction(SentimentLabel.NEUTRAL, 0.0, 0.6),
        ]
    )

    result = analyze(doc, signal, finbert=finbert)

    assert [m.normalized_value for m in result.mentions] == ["金融", "PPP", "REITs"]
    assert finbert.texts == [
        "PPP funding grew. REITs rose sharply.",
        "PPP funding grew. REITs rose sharply.",
        "PPP funding grew. REITs rose sharply. Risks remain high.",
    ]
    assert len(result.entity_aggregation) == _EXPECTED_ENTITY_AGGREGATIONS
    ppp = next(row for row in result.entity_aggregation if row.entity == "PPP")
    assert ppp.mention_count == 1
    assert ppp.positive_count == 1
    assert result.document_overall.weighted_score == _EXPECTED_WEIGHTED_SCORE
    assert result.document_overall.label is SentimentLabel.POSITIVE
    assert result.insight_summary.key_positive_driver == "PPP"
    assert result.insight_summary.recommendation == "Bullish"


def test_document_overall_weights_by_mention_frequency() -> None:
    doc = Document(content="PPP is strong. PPP remains attractive.", language="en")
    signal = InvestmentSignal(asset=["PPP", "REITs"])
    finbert = FakeFinBERT(
        [
            FinBERTPrediction(SentimentLabel.POSITIVE, 0.6, 0.6),
            FinBERTPrediction(SentimentLabel.NEGATIVE, -0.5, 0.5),
        ]
    )

    result = analyze(doc, signal, finbert=finbert)

    assert result.document_overall.weighted_score == round((0.6 * 2 + -0.5) / 3, 4)


def test_analyze_empty_signals_returns_neutral_result() -> None:
    doc = Document(content="No extracted signals here.", language="en")

    result = analyze(doc, InvestmentSignal(), finbert=FakeFinBERT())

    assert result.mentions == []
    assert result.entity_aggregation == []
    assert result.category_aggregation == []
    assert result.document_overall.weighted_score == 0.0
    assert result.document_overall.label is SentimentLabel.NEUTRAL
    assert result.insight_summary.key_positive_driver is None
    assert result.insight_summary.key_negative_driver is None
    assert result.insight_summary.conflicting_signals == []
    assert result.insight_summary.recommendation == "Neutral"


def test_analyze_falls_back_to_first_sentence_when_value_not_found() -> None:
    doc = Document(
        content="First sentence here. Second sentence mentions nothing.",
        language="en",
    )
    signal = InvestmentSignal(asset=["PPP"])
    finbert = FakeFinBERT()

    result = analyze(doc, signal, finbert=finbert)

    assert result.mentions[0].normalized_value == "PPP"
    assert finbert.texts == ["First sentence here. Second sentence mentions nothing."]


def test_model_for_language_selects_finbert_without_detection() -> None:
    assert model_for_language("zh") == CHINESE_MODEL
    assert model_for_language("zh-CN") == CHINESE_MODEL
    assert model_for_language("en") == ENGLISH_MODEL
    assert model_for_language("unknown") == ENGLISH_MODEL


def test_insight_summary_detects_conflicting_signals() -> None:
    doc = Document(content="PPP is strong. PPP faces risks.", language="en")
    signal = InvestmentSignal(asset=["PPP"], entity=["PPP"])
    finbert = FakeFinBERT(
        [
            FinBERTPrediction(SentimentLabel.POSITIVE, 0.9, 0.9),
            FinBERTPrediction(SentimentLabel.NEGATIVE, -0.2, 0.6),
        ]
    )

    result = analyze(doc, signal, finbert=finbert)

    assert result.insight_summary.conflicting_signals == ["PPP"]
    assert result.insight_summary.key_positive_driver == "PPP"
    assert result.insight_summary.key_negative_driver == "PPP"
    assert result.insight_summary.recommendation == "Slightly Bullish"


def test_analyze_fuses_finbert_and_rule_scores() -> None:
    doc = Document(content="Approval received. Funding closed.", language="en")
    signal = InvestmentSignal(asset=["Approval"])
    finbert = FakeFinBERT(
        [FinBERTPrediction(SentimentLabel.POSITIVE, _FINBERT_SCORE, _FINBERT_SCORE)]
    )
    matcher = _FakeMatcher(
        [
            {
                "canonical_event": "Approval",
                "matched_alias": "Permit",
                "similarity": _MATCHED_SIMILARITY,
            }
        ]
    )
    scorer = _FakeScorer(
        RuleScore("Approval", _RULE_SCORE, "Positive", "Policy Alpha")
    )

    result = analyze(
        doc,
        signal,
        finbert=finbert,
        matcher=matcher,
        scorer=scorer,
    )
    mention = result.mentions[0]

    assert mention.matched_event == "Approval"
    assert mention.matched_alias == "Permit"
    assert mention.semantic_similarity == _MATCHED_SIMILARITY
    assert mention.rule_score == _RULE_SCORE
    assert mention.rule_polarity == "Positive"
    assert mention.final_score == _FUSED_SCORE


def test_analyze_applies_rule_score_zero_when_no_match() -> None:
    doc = Document(content="Approval received.", language="en")
    signal = InvestmentSignal(asset=["Approval"])
    finbert = FakeFinBERT(
        [FinBERTPrediction(SentimentLabel.POSITIVE, _FINBERT_SCORE, _FINBERT_SCORE)]
    )

    result = analyze(
        doc,
        signal,
        finbert=finbert,
        matcher=_FakeMatcher([]),
        scorer=_FakeScorer(),
    )
    mention = result.mentions[0]

    assert mention.matched_event is None
    assert mention.rule_score == 0.0
    assert mention.final_score == _FUSED_WITHOUT_RULE


def test_analyze_without_event_pipeline_keeps_finbert_score() -> None:
    doc = Document(content="Approval received.", language="en")
    signal = InvestmentSignal(asset=["Approval"])
    finbert = FakeFinBERT(
        [FinBERTPrediction(SentimentLabel.POSITIVE, _FINBERT_SCORE, _FINBERT_SCORE)]
    )

    result = analyze(doc, signal, finbert=finbert)
    mention = result.mentions[0]

    assert mention.matched_event is None
    assert mention.rule_score == 0.0
    assert mention.final_score == _FINBERT_SCORE

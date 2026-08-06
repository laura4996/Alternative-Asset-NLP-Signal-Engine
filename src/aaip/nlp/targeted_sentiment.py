"""Targeted FinBERT sentiment analysis over extracted investment signals.

For every extracted signal the article is split into natural sentences, the
sentence mentioning the signal is located, and FinBERT runs on a three-sentence
context window (previous + current + next). Aggregation is deterministic and no
document-level sentiment is computed directly.
"""

# ruff: noqa: ANN401

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from ..domain.models import (
    CategorySentimentAggregate,
    Document,
    DocumentOverallSentiment,
    EntitySentimentAggregate,
    InvestmentSignal,
    MentionSentiment,
    Recommendation,
    SentimentInsightSummary,
    SentimentLabel,
    TargetedSentimentResult,
)

ENGLISH_MODEL = "yiyanghkust/finbert-tone"
CHINESE_MODEL = "yiyanghkust/finbert-tone-chinese"

_CATEGORIES = ("region", "industry", "asset", "entity", "keywords")
_QUOTE_CHARS = "\"'\u201D\u2019\u300D\u300F\uFF09\u3011\u300B"
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?。\uFF01\uFF1F\uFF1B;])\s+"
    r"|(?<=[.!?。\uFF01\uFF1F\uFF1B;][" + _QUOTE_CHARS + r"])\s+"
    r"|(?<=[。\uFF01\uFF1F\uFF1B;])(?![" + _QUOTE_CHARS + r"])(?=\S)"
    r"|(?<=[。\uFF01\uFF1F\uFF1B;][" + _QUOTE_CHARS + r"])(?=\S)"
)
_ABBREVIATIONS = frozenset(
    {
        "approx.",
        "co.",
        "corp.",
        "dept.",
        "dr.",
        "e.g.",
        "etc.",
        "gov.",
        "i.e.",
        "inc.",
        "jr.",
        "ltd.",
        "mr.",
        "mrs.",
        "ms.",
        "mt.",
        "no.",
        "prof.",
        "sr.",
        "st.",
        "u.k.",
        "u.s.",
        "univ.",
        "vs.",
    }
)
_MAX_TOP_ENTITIES = 3
_MAX_LENGTH = 512
_POSITIVE_LABEL_THRESHOLD = 0.05
_NEGATIVE_LABEL_THRESHOLD = -0.05
_BULLISH_THRESHOLD = 0.35
_SLIGHTLY_BULLISH_THRESHOLD = 0.10
_SLIGHTLY_BEARISH_THRESHOLD = -0.10
_BEARISH_THRESHOLD = -0.35


def split_sentences(text: str) -> list[str]:
    """Split mixed Chinese/English text into natural sentences."""
    if not text:
        return []
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(text)]
    sentences: list[str] = []
    for part in parts:
        if not part:
            continue
        if sentences and _ends_with_abbreviation(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences


def build_context_window(sentences: list[str], index: int) -> str:
    """Join the previous, current, and next sentence around ``index``."""
    if not sentences:
        return ""
    start = max(0, index - 1)
    end = min(len(sentences), index + 2)
    return " ".join(sentences[start:end])


@dataclass(frozen=True)
class FinBERTPrediction:
    """Normalized FinBERT output for one context window."""

    label: SentimentLabel
    score: float
    confidence: float


class FinBERTClient:
    """Lazy wrapper around a HuggingFace FinBERT sentiment pipeline."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or ENGLISH_MODEL
        self._pipeline: Any | None = None

    @property
    def model(self) -> str:
        return self.model_name

    def predict(self, text: str) -> FinBERTPrediction:
        """Predict sentiment for one text and return a three-way result."""
        if self._pipeline is None:
            self._pipeline = self._load_pipeline()
        scores = self._parse_scores(self._pipeline(text, top_k=None))
        best = max(scores, key=lambda item: float(item["score"]))
        label = _normalize_label(str(best["label"]))
        confidence = float(best["score"])
        return FinBERTPrediction(
            label=label,
            score=_score_for_label(label, confidence),
            confidence=confidence,
        )

    def _load_pipeline(self) -> Any:
        # Both FinBERT checkpoints are BERT sequence classifiers whose
        # config.json predates transformers' ``model_type`` requirement.
        from transformers import (  # noqa: PLC0415
            BertConfig,
            BertForSequenceClassification,
            BertTokenizer,
            TextClassificationPipeline,
        )

        config = BertConfig.from_pretrained(self.model_name)
        tokenizer = BertTokenizer.from_pretrained(self.model_name)
        model = BertForSequenceClassification.from_pretrained(
            self.model_name, config=config
        )
        return TextClassificationPipeline(
            model=model,
            tokenizer=tokenizer,
            device=-1,
            truncation=True,
            max_length=_MAX_LENGTH,
        )

    @staticmethod
    def _parse_scores(raw: Any) -> list[dict[str, Any]]:
        if isinstance(raw, dict) and "label" in raw:
            return [raw]
        if isinstance(raw, list) and raw:
            if isinstance(raw[0], list):
                return list(raw[0])
            if isinstance(raw[0], dict):
                return list(raw)
        message = f"Unexpected FinBERT output: {raw!r}"
        raise RuntimeError(message)


_MODEL_CACHE: dict[str, FinBERTClient] = {}


def model_for_language(language: str) -> str:
    """Return the FinBERT model for a language without detecting it."""
    if (language or "").strip().lower().startswith("zh"):
        return CHINESE_MODEL
    return ENGLISH_MODEL


def get_finbert(language: str) -> FinBERTClient:
    """Return a process-wide FinBERT client, loading each model only once."""
    model_name = model_for_language(language)
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = FinBERTClient(model_name)
    return _MODEL_CACHE[model_name]


def clear_finbert_cache() -> None:
    """Drop cached FinBERT clients, mainly for tests."""
    _MODEL_CACHE.clear()


def analyze(
    document: Document,
    investment_signals: InvestmentSignal,
    finbert: FinBERTClient | None = None,
    matcher: Any | None = None,
    scorer: Any | None = None,
) -> TargetedSentimentResult:
    """Run targeted sentiment analysis for every extracted signal.

    Each signal value produces one mention record. The signal is located in its
    first matching sentence; if it never appears verbatim, the first sentence is
    used so the analysis always stays bounded to a local context window.

    When ``matcher`` and ``scorer`` are provided, every mention runs through
    semantic event matching, the rule layer, and score fusion:
    ``final_score = 0.6 * finbert_score + 0.4 * rule_score``.
    """
    client = finbert or get_finbert(document.language)
    sentences = split_sentences(document.content or "")
    mentions: list[MentionSentiment] = []

    for category, values in investment_signals.model_dump().items():
        for value in values:
            if not value:
                continue
            index = _locate_sentence(sentences, value) if sentences else 0
            context = build_context_window(sentences, index) or value
            prediction = client.predict(context)
            matched_event: str | None = None
            matched_alias: str | None = None
            semantic_similarity: float | None = None
            rule_score = 0.0
            rule_polarity: str | None = None
            final_score = prediction.score
            if matcher is not None and scorer is not None:
                top_match = next(iter(matcher.match(context)), None)
                rule = scorer.score(top_match) if top_match is not None else None
                if rule is not None:
                    matched_event = rule.canonical_event
                    matched_alias = str(top_match.get("matched_alias") or "")
                    semantic_similarity = round(
                        float(top_match.get("similarity") or 0.0), 4
                    )
                    rule_score = round(float(rule.rule_score), 4)
                    rule_polarity = rule.rule_polarity
                final_score = round(0.6 * prediction.score + 0.4 * rule_score, 4)
            mentions.append(
                MentionSentiment(
                    matched_text=value,
                    normalized_value=value,
                    category=category,
                    context_window=context,
                    sentiment_label=prediction.label,
                    sentiment_score=prediction.score,
                    confidence=prediction.confidence,
                    model=client.model,
                    matched_event=matched_event,
                    matched_alias=matched_alias,
                    semantic_similarity=semantic_similarity,
                    rule_score=rule_score,
                    rule_polarity=rule_polarity,
                    final_score=final_score,
                )
            )

    overall = _document_overall(document, mentions)
    return TargetedSentimentResult(
        mentions=mentions,
        entity_aggregation=_aggregate_entities(mentions),
        category_aggregation=_aggregate_categories(mentions),
        document_overall=overall,
        insight_summary=_insight_summary(mentions, overall),
    )


def _locate_sentence(sentences: list[str], target: str) -> int:
    lowered = target.strip().lower()
    for index, sentence in enumerate(sentences):
        if lowered and lowered in sentence.lower():
            return index
    return 0


def _ends_with_abbreviation(sentence: str) -> bool:
    lowered = sentence.strip().lower()
    return any(lowered.endswith(abbr) for abbr in _ABBREVIATIONS)


def _normalize_label(raw: str) -> SentimentLabel:
    lowered = raw.strip().lower()
    if "positive" in lowered:
        return SentimentLabel.POSITIVE
    if "negative" in lowered:
        return SentimentLabel.NEGATIVE
    return SentimentLabel.NEUTRAL


def _score_for_label(label: SentimentLabel, confidence: float) -> float:
    if label is SentimentLabel.POSITIVE:
        return round(confidence, 4)
    if label is SentimentLabel.NEGATIVE:
        return round(-confidence, 4)
    return 0.0


def _aggregate_entities(
    mentions: list[MentionSentiment],
) -> list[EntitySentimentAggregate]:
    groups: dict[tuple[str, str], list[MentionSentiment]] = defaultdict(list)
    for mention in mentions:
        groups[(mention.normalized_value, mention.category)].append(mention)

    rows: list[EntitySentimentAggregate] = []
    for (entity, category), items in groups.items():
        scores = [item.sentiment_score for item in items]
        rows.append(
            EntitySentimentAggregate(
                entity=entity,
                category=category,
                mention_count=len(items),
                average_sentiment=_mean(scores),
                positive_count=_count_label(items, SentimentLabel.POSITIVE),
                neutral_count=_count_label(items, SentimentLabel.NEUTRAL),
                negative_count=_count_label(items, SentimentLabel.NEGATIVE),
                representative_context=max(
                    items, key=lambda item: item.confidence
                ).context_window,
            )
        )
    return sorted(rows, key=lambda row: (-row.average_sentiment, row.entity))


def _aggregate_categories(
    mentions: list[MentionSentiment],
) -> list[CategorySentimentAggregate]:
    by_category: dict[str, list[MentionSentiment]] = defaultdict(list)
    for mention in mentions:
        by_category[mention.category].append(mention)

    rows: list[CategorySentimentAggregate] = []
    for category in _CATEGORIES:
        items = by_category.get(category)
        if not items:
            continue
        averages = _entity_averages(items)
        top_positive = [
            entity
            for entity, average in sorted(
                averages.items(), key=lambda pair: (-pair[1], pair[0])
            )
            if average > 0
        ][:_MAX_TOP_ENTITIES]
        top_negative = [
            entity
            for entity, average in sorted(
                averages.items(), key=lambda pair: (pair[1], pair[0])
            )
            if average < 0
        ][:_MAX_TOP_ENTITIES]
        average = _mean([item.sentiment_score for item in items])
        rows.append(
            CategorySentimentAggregate(
                category=category,
                average_sentiment=average,
                trend=_label_for_score(average),
                top_positive_entities=top_positive,
                top_negative_entities=top_negative,
            )
        )
    return rows


def _entity_averages(items: list[MentionSentiment]) -> dict[str, float]:
    scores_by_entity: dict[str, list[float]] = defaultdict(list)
    for item in items:
        scores_by_entity[item.normalized_value].append(item.sentiment_score)
    return {entity: _mean(scores) for entity, scores in scores_by_entity.items()}


def _document_overall(
    document: Document,
    mentions: list[MentionSentiment],
) -> DocumentOverallSentiment:
    if not mentions:
        return DocumentOverallSentiment(
            weighted_score=0.0, label=SentimentLabel.NEUTRAL
        )
    weights = [_mention_frequency(document, mention.matched_text) for mention in mentions]
    total = sum(weights)
    weighted = (
        sum(
            mention.sentiment_score * weight
            for mention, weight in zip(mentions, weights, strict=True)
        )
        / total
    )
    score = round(weighted, 4)
    return DocumentOverallSentiment(weighted_score=score, label=_label_for_score(score))


def _mention_frequency(document: Document, value: str) -> int:
    target = value.strip().lower()
    if not target:
        return 1
    return max(1, (document.content or "").lower().count(target))


def _insight_summary(
    mentions: list[MentionSentiment],
    overall: DocumentOverallSentiment,
) -> SentimentInsightSummary:
    positive = [item for item in mentions if item.sentiment_label is SentimentLabel.POSITIVE]
    negative = [item for item in mentions if item.sentiment_label is SentimentLabel.NEGATIVE]
    labels_by_entity: dict[str, set[SentimentLabel]] = defaultdict(set)
    for item in mentions:
        labels_by_entity[item.normalized_value].add(item.sentiment_label)

    conflicting = sorted(
        entity
        for entity, labels in labels_by_entity.items()
        if SentimentLabel.POSITIVE in labels and SentimentLabel.NEGATIVE in labels
    )
    return SentimentInsightSummary(
        key_positive_driver=_best_mention(positive, max),
        key_negative_driver=_best_mention(negative, min),
        conflicting_signals=conflicting,
        recommendation=_recommendation(overall.weighted_score, conflicting),
    )


def _best_mention(mentions: list[MentionSentiment], pick: Any) -> str | None:
    if not mentions:
        return None
    return pick(
        mentions, key=lambda item: (item.sentiment_score, item.confidence)
    ).normalized_value


def _recommendation(score: float, conflicting: list[str]) -> Recommendation:
    has_conflict = bool(conflicting)
    if score >= _BULLISH_THRESHOLD:
        return Recommendation.SLIGHTLY_BULLISH if has_conflict else Recommendation.BULLISH
    if score >= _SLIGHTLY_BULLISH_THRESHOLD:
        return Recommendation.SLIGHTLY_BULLISH
    if score > _SLIGHTLY_BEARISH_THRESHOLD:
        return Recommendation.NEUTRAL
    if score > _BEARISH_THRESHOLD:
        return Recommendation.SLIGHTLY_BEARISH
    return Recommendation.SLIGHTLY_BEARISH if has_conflict else Recommendation.BEARISH


def _count_label(items: list[MentionSentiment], label: SentimentLabel) -> int:
    return sum(1 for item in items if item.sentiment_label is label)


def _label_for_score(score: float) -> SentimentLabel:
    if score > _POSITIVE_LABEL_THRESHOLD:
        return SentimentLabel.POSITIVE
    if score < _NEGATIVE_LABEL_THRESHOLD:
        return SentimentLabel.NEGATIVE
    return SentimentLabel.NEUTRAL


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)

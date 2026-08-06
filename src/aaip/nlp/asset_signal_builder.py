"""Aggregate mention-level outputs into event-driven category signals.

This module only combines existing pipeline outputs. It performs no NLP and
loads no models; the event knowledge base is used solely to map a canonical
event to its alpha type.
"""

from __future__ import annotations

from collections import defaultdict

from ..domain.models import (
    AlphaExposure,
    CategorySignal,
    Document,
    EventContribution,
    InvestmentSignal,
    MentionSentiment,
    TargetedSentimentResult,
)
from .event_kb import EventKnowledgeBase

_BULLISH_THRESHOLD = 0.05
_BEARISH_THRESHOLD = -0.05


class CategorySignalBuilder:
    """Build one investment signal per extracted category value."""

    def __init__(self, event_kb: EventKnowledgeBase | None = None) -> None:
        self._event_kb = event_kb or EventKnowledgeBase()

    def build(
        self,
        _document: Document,
        investment_signals: InvestmentSignal,
        sentiment_result: TargetedSentimentResult,
    ) -> list[CategorySignal]:
        """Build category signals from one document's sentiment mentions."""
        mentions_by_key: dict[
            tuple[str, str], list[MentionSentiment]
        ] = defaultdict(list)
        for mention in sentiment_result.mentions:
            mentions_by_key[(mention.category, mention.normalized_value)].append(
                mention
            )

        signals: list[CategorySignal] = []
        for category, values in investment_signals.model_dump().items():
            for value in values:
                signals.append(
                    self._build_signal(
                        category,
                        value,
                        mentions_by_key.get((category, value), []),
                    )
                )
        return signals

    def _build_signal(
        self,
        category: str,
        value: str,
        mentions: list[MentionSentiment],
    ) -> CategorySignal:
        by_event: dict[str, list[MentionSentiment]] = defaultdict(list)
        for mention in mentions:
            if mention.matched_event:
                by_event[mention.matched_event].append(mention)

        contributions = [
            _aggregate_event(event, event_mentions)
            for event, event_mentions in by_event.items()
        ]
        _apply_weights(contributions)
        fusion_score = _final_score(contributions)
        return self.assemble_signal(
            category=category,
            value=value,
            contributions=contributions,
            fusion_score=fusion_score,
            confidence=_signal_confidence(mentions),
        )

    def assemble_signal(
        self,
        category: str,
        value: str,
        contributions: list[EventContribution],
        fusion_score: float,
        confidence: float,
    ) -> CategorySignal:
        ordered = sorted(
            contributions,
            key=lambda item: abs(item.contribution_weight),
            reverse=True,
        )
        alpha_types: list[str] = []
        for contribution in ordered:
            alpha_type = self.alpha_type_for(contribution.event)
            if alpha_type and alpha_type not in alpha_types:
                alpha_types.append(alpha_type)

        exposure_by_type: dict[str, float] = defaultdict(float)
        for contribution in ordered:
            alpha_type = self.alpha_type_for(contribution.event)
            if alpha_type:
                exposure_by_type[alpha_type] += contribution.contribution_weight
        alpha_exposure = [
            AlphaExposure(
                alpha_type=alpha_type,
                contribution_weight=round(weight, 4),
            )
            for alpha_type, weight in sorted(
                exposure_by_type.items(),
                key=lambda pair: (abs(pair[1]), pair[0]),
                reverse=True,
            )
        ]

        return CategorySignal(
            category=category,
            value=value,
            fusion_score=fusion_score,
            affected_events=[item.event for item in ordered],
            alpha_types=alpha_types,
            alpha_exposure=alpha_exposure,
            event_contributions=ordered,
            signal_confidence=confidence,
            signal_label=_label_for_score(fusion_score),
        )

    def alpha_type_for(self, canonical_event: str) -> str:
        event = self._event_kb.get_event_by_canonical_name(canonical_event)
        return event.alpha_type if event is not None else ""


def merge_category_signals(
    signals: list[CategorySignal],
) -> list[CategorySignal]:
    """Merge per-document category signals into corpus-level signals."""
    contributions_by_key: dict[
        tuple[str, str], list[EventContribution]
    ] = defaultdict(list)
    confidence_by_key: dict[tuple[str, str], list[float]] = defaultdict(list)
    for signal in signals:
        key = (signal.category, signal.value)
        contributions_by_key[key].extend(signal.event_contributions)
        confidence_by_key[key].append(signal.signal_confidence)

    builder = CategorySignalBuilder()
    merged: list[CategorySignal] = []
    for (category, value), contributions in contributions_by_key.items():
        by_event: dict[str, list[EventContribution]] = defaultdict(list)
        for contribution in contributions:
            by_event[contribution.event].append(contribution)
        aggregated: list[EventContribution] = []
        for event, items in by_event.items():
            representative = max(
                items,
                key=lambda item: abs(item.fusion_score),
            )
            aggregated.append(
                EventContribution(
                    event=event,
                    rule_score=_mean([item.rule_score for item in items]),
                    finbert_score=_mean([item.finbert_score for item in items]),
                    fusion_score=_mean([item.fusion_score for item in items]),
                    contribution_weight=0.0,
                    semantic_similarity=representative.semantic_similarity,
                    matched_alias=representative.matched_alias,
                    sentence_window=representative.sentence_window,
                )
            )
        _apply_weights(aggregated)
        confidence_values = confidence_by_key.get((category, value)) or [0.0]
        merged.append(
            builder.assemble_signal(
                category=category,
                value=value,
                contributions=aggregated,
                fusion_score=_final_score(aggregated),
                confidence=round(
                    sum(confidence_values) / len(confidence_values)
                ),
            )
        )
    merged.sort(key=lambda signal: abs(signal.fusion_score), reverse=True)
    return merged


def _aggregate_event(
    event: str,
    mentions: list[MentionSentiment],
) -> EventContribution:
    representative = max(
        mentions,
        key=lambda mention: abs(mention.final_score),
    )
    return EventContribution(
        event=event,
        rule_score=_mean([mention.rule_score for mention in mentions]),
        finbert_score=_mean([mention.sentiment_score for mention in mentions]),
        fusion_score=_mean([mention.final_score for mention in mentions]),
        contribution_weight=0.0,
        semantic_similarity=representative.semantic_similarity,
        matched_alias=representative.matched_alias,
        sentence_window=representative.context_window,
    )


def _apply_weights(contributions: list[EventContribution]) -> None:
    total_abs = sum(abs(item.fusion_score) for item in contributions)
    count = len(contributions)
    for item in contributions:
        if total_abs > 0:
            weight = abs(item.fusion_score) / total_abs
        elif count:
            weight = 1.0 / count
        else:
            weight = 0.0
        item.contribution_weight = round(weight * item.fusion_score, 4)


def _final_score(contributions: list[EventContribution]) -> float:
    return round(
        sum(item.contribution_weight for item in contributions),
        4,
    )


def _signal_confidence(mentions: list[MentionSentiment]) -> float:
    matched = [mention for mention in mentions if mention.matched_event]
    similarities = [
        mention.semantic_similarity
        for mention in matched
        if mention.semantic_similarity is not None
    ]
    confidences = [mention.confidence for mention in matched]
    consistency = len(matched) / len(mentions) if mentions else 0.0
    similarity_score = _mean(similarities) if similarities else 0.0
    confidence_score = _mean(confidences) if confidences else 0.0
    raw = 100 * (
        0.4 * similarity_score
        + 0.4 * confidence_score
        + 0.2 * consistency
    )
    return max(0.0, min(100.0, round(raw)))


def _label_for_score(score: float) -> str:
    if score >= _BULLISH_THRESHOLD:
        return "Bullish"
    if score <= _BEARISH_THRESHOLD:
        return "Bearish"
    return "Neutral"


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)

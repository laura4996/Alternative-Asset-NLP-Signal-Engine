"""Rule-layer scoring for a canonical event match.

The score and polarity are read directly from the event knowledge base (the
rule-layer CSV). No NLP is performed here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .event_kb import EventKnowledgeBase


@dataclass(frozen=True)
class RuleScore:
    """Rule-layer result for the top-1 semantic event match."""

    canonical_event: str
    rule_score: float
    rule_polarity: str
    alpha_type: str


class RuleScorer:
    """Return rule scores by canonical event name."""

    def __init__(self, event_kb: EventKnowledgeBase | None = None) -> None:
        self._event_kb = event_kb or EventKnowledgeBase()

    def score(self, top_match: Mapping[str, Any] | None) -> RuleScore | None:
        """Score the top-1 semantic match, or return ``None`` when unknown."""
        if top_match is None:
            return None
        canonical = str(top_match.get("canonical_event") or "")
        if not canonical:
            return None
        event = self._event_kb.get_event_by_canonical_name(canonical)
        if event is None:
            return None
        return RuleScore(
            canonical_event=event.canonical_name,
            rule_score=round(float(event.score), 4),
            rule_polarity=event.polarity,
            alpha_type=event.alpha_type,
        )

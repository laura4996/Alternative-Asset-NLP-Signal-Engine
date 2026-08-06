"""Tests for the rule scorer."""

from __future__ import annotations

from pathlib import Path

import pytest

from aaip.nlp.event_kb import EventKnowledgeBase
from aaip.nlp.rule_scorer import RuleScore, RuleScorer


@pytest.fixture
def event_kb(tmp_path: Path) -> EventKnowledgeBase:
    path = tmp_path / "events.csv"
    path.write_text(
        "event_id,canonical_name,polarity,score,alpha_type,aliases\n"
        '1,Approval,Positive,0.8,Policy Alpha,"Approval"\n'
        '2,Default,Negative,-1.0,Credit Alpha,"Default"\n',
        encoding="utf-8",
    )
    return EventKnowledgeBase(path)


def test_scores_top_match_from_knowledge_base(event_kb: EventKnowledgeBase) -> None:
    scorer = RuleScorer(event_kb)

    result = scorer.score(
        {
            "canonical_event": "Approval",
            "matched_alias": "Approval",
            "similarity": 0.9,
        }
    )

    assert result == RuleScore("Approval", 0.8, "Positive", "Policy Alpha")


def test_returns_none_for_unknown_or_missing_match(
    event_kb: EventKnowledgeBase,
) -> None:
    scorer = RuleScorer(event_kb)

    assert scorer.score({"canonical_event": "Unknown", "similarity": 0.9}) is None
    assert scorer.score(None) is None
    assert scorer.score({}) is None

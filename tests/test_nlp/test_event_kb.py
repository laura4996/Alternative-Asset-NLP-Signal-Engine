"""Tests for the event knowledge base CSV loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from aaip.nlp.event_kb import EventKnowledgeBase

_POSITIVE_SCORE = 0.8


@pytest.fixture
def event_csv(tmp_path: Path) -> Path:
    path = tmp_path / "event_rule_layer.csv"
    path.write_text(
        "event_id,canonical_name,polarity,score,alpha_type,aliases\n"
        '1,Approval,Positive,0.8,Policy Alpha,"Approval、Green Light、Permit"\n'
        '2,Funding,Negative,0.6,Capital Flow Alpha,"Funding、New Round"\n',
        encoding="utf-8",
    )
    return path


def test_loads_events_and_parses_aliases(event_csv: Path) -> None:
    kb = EventKnowledgeBase(event_csv)

    events = kb.get_all_events()

    assert [event.event_id for event in events] == [1, 2]
    assert events[0].canonical_name == "Approval"
    assert events[0].polarity == "Positive"
    assert events[0].score == _POSITIVE_SCORE
    assert events[0].alpha_type == "Policy Alpha"
    assert events[0].aliases == ("Approval", "Green Light", "Permit")


def test_aliases_are_exposed_across_all_events(event_csv: Path) -> None:
    kb = EventKnowledgeBase(event_csv)

    assert kb.get_all_aliases() == [
        "Approval",
        "Green Light",
        "Permit",
        "Funding",
        "New Round",
    ]


def test_events_are_cached_after_first_load(event_csv: Path) -> None:
    kb = EventKnowledgeBase(event_csv)
    first = kb.get_all_events()

    event_csv.write_text(
        'event_id,canonical_name,polarity,score,alpha_type,aliases\n'
        '99,Changed,Neutral,0.0,Macro Alpha,"Changed"\n',
        encoding="utf-8",
    )

    assert kb.get_all_events() == first


def test_canonical_name_is_added_to_aliases_when_missing(tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    path.write_text(
        'event_id,canonical_name,polarity,score,alpha_type,aliases\n'
        '1,Approval,Positive,0.8,Operations Alpha,"Green Light"\n',
        encoding="utf-8",
    )
    kb = EventKnowledgeBase(path)

    event = kb.get_all_events()[0]

    assert event.aliases == ("Approval", "Green Light")
    assert kb.get_event_by_canonical_name("Approval").event_id == 1
    assert kb.get_event_by_alias("Green Light").canonical_name == "Approval"


def test_empty_csv_raises(event_csv: Path) -> None:
    event_csv.write_text(
        "event_id,canonical_name,polarity,score,alpha_type,aliases\n",
        encoding="utf-8",
    )
    kb = EventKnowledgeBase(event_csv)

    with pytest.raises(ValueError, match="No events"):
        kb.get_all_events()

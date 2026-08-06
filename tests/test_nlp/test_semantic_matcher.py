"""Tests for the semantic matcher using a deterministic fake embedder."""

from __future__ import annotations

from pathlib import Path

import pytest

from aaip.nlp.event_kb import EventKnowledgeBase
from aaip.nlp.semantic_matcher import (
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TOP_K,
    SemanticMatcher,
    clear_model_cache,
)


@pytest.fixture
def event_kb(tmp_path: Path) -> EventKnowledgeBase:
    path = tmp_path / "events.csv"
    path.write_text(
        "event_id,canonical_name,polarity,score,aliases\n"
        '1,Approval,Positive,0.8,"Approval、Green Light、Permit"\n'
        '2,Funding,Negative,0.6,"Funding、New Round"\n',
        encoding="utf-8",
    )
    return EventKnowledgeBase(path)


def _fake_embedder(texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for text in texts:
        lowered = text.lower()
        if "approval" in lowered:
            vectors.append([1.0, 0.0, 0.0, 0.0, 0.0])
        elif "green light" in lowered:
            vectors.append([0.0, 1.0, 0.0, 0.0, 0.0])
        elif "permit" in lowered:
            vectors.append([0.0, 0.0, 1.0, 0.0, 0.0])
        elif "funding" in lowered or "new round" in lowered:
            vectors.append([0.0, 0.0, 0.0, 1.0, 0.0])
        else:
            vectors.append([0.2, 0.2, 0.2, 0.2, 0.2])
    return vectors


def test_match_returns_top_k_above_threshold(event_kb: EventKnowledgeBase) -> None:
    matcher = SemanticMatcher(
        event_kb,
        top_k=3,
        min_similarity=0.75,
        embedder=_fake_embedder,
    )

    matches = matcher.match("the project got approval")

    assert matches == [
        {
            "canonical_event": "Approval",
            "matched_alias": "Approval",
            "similarity": 1.0,
        }
    ]


def test_match_returns_multiple_candidates(event_kb: EventKnowledgeBase) -> None:
    matcher = SemanticMatcher(
        event_kb,
        top_k=2,
        min_similarity=0.75,
        embedder=_fake_embedder,
    )

    matches = matcher.match("funding round closed")

    assert [match["canonical_event"] for match in matches] == ["Funding", "Funding"]
    assert [match["matched_alias"] for match in matches] == ["Funding", "New Round"]


def test_match_returns_empty_below_threshold(event_kb: EventKnowledgeBase) -> None:
    matcher = SemanticMatcher(event_kb, embedder=_fake_embedder)

    assert matcher.match("completely unrelated content") == []


def test_aliases_are_embedded_and_cached(event_kb: EventKnowledgeBase) -> None:
    matcher = SemanticMatcher(event_kb, embedder=_fake_embedder)

    matcher.match("approval")
    matcher.match("approval again")

    assert matcher._cache_built  # noqa: SLF001
    assert set(matcher._alias_embeddings) == {  # noqa: SLF001
        "Approval",
        "Green Light",
        "Permit",
        "Funding",
        "New Round",
    }


def test_defaults_match_module_constants() -> None:
    matcher = SemanticMatcher()

    assert matcher.top_k == DEFAULT_TOP_K
    assert matcher.min_similarity == DEFAULT_MIN_SIMILARITY


def test_clear_model_cache_runs() -> None:
    clear_model_cache()

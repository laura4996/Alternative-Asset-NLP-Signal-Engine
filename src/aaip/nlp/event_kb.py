"""Event knowledge base backed by the rule-layer CSV.

This module only loads, parses, and caches the CSV. NLP (embedding,
matching, and scoring) lives in separate modules.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

_DEFAULT_CSV_PATH = (
    Path(__file__).resolve().parent.parent.parent.parent
    / "config"
    / "event_rule_layer.csv"
)
_ALIAS_SEPARATOR = "\u3001"


@dataclass(frozen=True)
class Event:
    """One canonical event and its rule-layer metadata."""

    event_id: int
    canonical_name: str
    polarity: str
    score: float
    alpha_type: str
    aliases: tuple[str, ...]


class EventKnowledgeBase:
    """Load and cache :class:`Event` objects from ``event_rule_layer.csv``."""

    def __init__(self, csv_path: str | Path | None = None) -> None:
        self._csv_path = Path(csv_path) if csv_path is not None else _DEFAULT_CSV_PATH
        self._events: list[Event] | None = None
        self._aliases: list[str] | None = None
        self._by_canonical: dict[str, Event] | None = None
        self._by_alias: dict[str, Event] | None = None

    def get_all_events(self) -> list[Event]:
        """Return every event, loading and caching the CSV on first call."""
        if self._events is None:
            self._load()
        return list(self._events)

    def get_all_aliases(self) -> list[str]:
        """Return every alias across all events, in CSV order."""
        if self._aliases is None:
            self._aliases = [
                alias
                for event in self.get_all_events()
                for alias in event.aliases
            ]
        return list(self._aliases)

    def get_event_by_canonical_name(self, name: str) -> Event | None:
        """Look up an event by its canonical name."""
        if self._by_canonical is None:
            self._by_canonical = {
                event.canonical_name: event for event in self.get_all_events()
            }
        return self._by_canonical.get(name)

    def get_event_by_alias(self, alias: str) -> Event | None:
        """Look up the first event that owns an alias."""
        if self._by_alias is None:
            self._by_alias = {}
            for event in self.get_all_events():
                for item in event.aliases:
                    self._by_alias.setdefault(item, event)
        return self._by_alias.get(alias)

    def _load(self) -> None:
        with self._csv_path.open(encoding="utf-8", newline="") as fh:
            events = [self._parse_row(row) for row in csv.DictReader(fh)]
        if not events:
            message = f"No events found in {self._csv_path}"
            raise ValueError(message)
        self._events = events

    @classmethod
    def _parse_row(cls, row: dict[str, str]) -> Event:
        canonical = (row.get("canonical_name") or "").strip()
        aliases = [
            item.strip()
            for item in (row.get("aliases") or "").split(_ALIAS_SEPARATOR)
            if item.strip()
        ]
        if canonical and canonical not in aliases:
            aliases.insert(0, canonical)
        return Event(
            event_id=int(row["event_id"]),
            canonical_name=canonical,
            polarity=(row.get("polarity") or "").strip(),
            score=float(row["score"]),
            alpha_type=(row.get("alpha_type") or "").strip(),
            aliases=tuple(aliases),
        )

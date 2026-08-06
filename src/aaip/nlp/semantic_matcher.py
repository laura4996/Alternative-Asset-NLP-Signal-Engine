"""Semantic event normalization with multilingual E5 embeddings.

The matcher maps a sentence window to the most similar event aliases and
returns top-K candidates. It performs no sentiment analysis and no scoring.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .event_kb import EventKnowledgeBase

DEFAULT_MODEL_NAME = "intfloat/multilingual-e5-small"
DEFAULT_TOP_K = 3
DEFAULT_MIN_SIMILARITY = 0.75

_QUERY_PREFIX = "query: "
_PASSAGE_PREFIX = "passage: "
_MAX_LENGTH = 512
_WHITESPACE_RE = re.compile(r"\s+")
_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}

Embedder = Callable[[list[str]], Sequence[Sequence[float]]]


@dataclass(frozen=True)
class SemanticMatch:
    """One candidate event returned by :class:`SemanticMatcher`."""

    canonical_event: str
    matched_alias: str
    similarity: float

    def as_dict(self) -> dict[str, Any]:
        """Return the JSON-friendly representation used by the pipeline."""
        return {
            "canonical_event": self.canonical_event,
            "matched_alias": self.matched_alias,
            "similarity": round(float(self.similarity), 4),
        }


class SemanticMatcher:
    """Embed a sentence window and compare it with every event alias."""

    def __init__(
        self,
        event_kb: EventKnowledgeBase | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        model_name: str = DEFAULT_MODEL_NAME,
        embedder: Embedder | None = None,
    ) -> None:
        self._event_kb = event_kb or EventKnowledgeBase()
        self.top_k = max(1, int(top_k))
        self.min_similarity = float(min_similarity)
        self.model_name = model_name
        self._embedder = embedder
        self._model: tuple[Any, Any] | None = None
        self._alias_events: dict[str, str] = {}
        self._alias_embeddings: dict[str, np.ndarray] = {}
        self._cache_built = False

    def match(self, text: str) -> list[dict[str, Any]]:
        """Return top-K matches with similarity at least ``min_similarity``."""
        query = _WHITESPACE_RE.sub(" ", text or "").strip()
        if not query:
            return []
        query_vector = self._embed([f"{_QUERY_PREFIX}{query}"])[0]
        candidates = [
            SemanticMatch(
                canonical_event=self._alias_events[alias],
                matched_alias=alias,
                similarity=float(np.dot(query_vector, alias_vector)),
            )
            for alias, alias_vector in self._get_alias_embeddings().items()
        ]
        matches = sorted(
            (item for item in candidates if item.similarity >= self.min_similarity),
            key=lambda item: (-item.similarity, item.matched_alias),
        )
        return [item.as_dict() for item in matches[: self.top_k]]

    def _embed(self, texts: list[str]) -> list[np.ndarray]:
        vectors = self._get_embedder()(texts)
        normalized: list[np.ndarray] = []
        for vector in vectors:
            array = np.asarray(vector, dtype=np.float64)
            norm = float(np.linalg.norm(array))
            normalized.append(array / norm if norm > 0 else array)
        return normalized

    def _get_embedder(self) -> Embedder:
        if self._embedder is not None:
            return self._embedder
        return self._model_embed

    def _get_alias_embeddings(self) -> dict[str, np.ndarray]:
        if self._cache_built:
            return self._alias_embeddings
        alias_to_canonical: dict[str, str] = {}
        for event in self._event_kb.get_all_events():
            for alias in event.aliases:
                alias_to_canonical.setdefault(alias, event.canonical_name)
        aliases = sorted(alias_to_canonical)
        vectors = self._embed(
            [f"{_PASSAGE_PREFIX}{alias}" for alias in aliases]
        )
        for alias, vector in zip(aliases, vectors, strict=True):
            self._alias_embeddings[alias] = vector
            self._alias_events[alias] = alias_to_canonical[alias]
        self._cache_built = True
        return self._alias_embeddings

    def _model_embed(self, texts: list[str]) -> list[list[float]]:
        tokenizer, model = self._get_model()
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=_MAX_LENGTH,
            return_tensors="pt",
        )
        import torch  # noqa: PLC0415

        with torch.inference_mode():
            outputs = model(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1).to(dtype=torch.float32)
        summed = (outputs.last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        return (summed / counts).tolist()

    def _get_model(self) -> tuple[Any, Any]:
        if self._model is None:
            self._model = self._load_model(self.model_name)
        return self._model

    @staticmethod
    def _load_model(model_name: str) -> tuple[Any, Any]:
        if model_name not in _MODEL_CACHE:
            from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            model.eval()
            _MODEL_CACHE[model_name] = (tokenizer, model)
        return _MODEL_CACHE[model_name]


def clear_model_cache() -> None:
    """Drop cached E5 models, mainly for tests."""
    _MODEL_CACHE.clear()

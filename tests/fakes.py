"""Shared test doubles for AAIP tests."""

from __future__ import annotations

from aaip.application.ports import LLMPort
from aaip.domain.models import SentimentLabel
from aaip.nlp.targeted_sentiment import FinBERTPrediction


class FakeLLM(LLMPort):
    """LLMPort double that returns a canned response and records prompts."""

    def __init__(self, response: str = "{}") -> None:
        self.response = response
        self.prompts: list[str] = []
        self.system_prompts: list[str] = []

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.prompts.append(prompt)
        self.system_prompts.append(system_prompt or "")
        _ = (temperature, max_tokens)
        return self.response


class FakeFinBERT:
    """FinBERT double that returns canned predictions and records inputs."""

    def __init__(self, predictions: list[FinBERTPrediction] | None = None) -> None:
        self.model = "fake/finbert-tone"
        self._predictions = list(predictions or [])
        self.texts: list[str] = []

    def predict(self, text: str) -> FinBERTPrediction:
        self.texts.append(text)
        if self._predictions:
            return self._predictions.pop(0)
        return FinBERTPrediction(SentimentLabel.NEUTRAL, 0.0, 0.5)

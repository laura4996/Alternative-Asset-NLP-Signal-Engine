"""FinBERT sentiment stage for the document pipeline."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from ..domain.models import Document, InvestmentSignal, TargetedSentimentResult
from ..nlp.rule_scorer import RuleScorer
from ..nlp.semantic_matcher import SemanticMatcher
from ..nlp.targeted_sentiment import analyze as analyze_targeted_sentiment
from .base import BasePipelineStage, PipelineContext

SentimentAnalyzer = Callable[[Document, InvestmentSignal], TargetedSentimentResult]

_NO_SIGNAL_MESSAGE = (
    "FinBERTSentimentStage requires 'investment_signal' in document metadata"
)


class FinBERTSentimentStage(BasePipelineStage):
    """Run semantic matching, rule scoring, FinBERT, and score fusion."""

    def __init__(
        self,
        analyzer: SentimentAnalyzer | None = None,
        matcher: SemanticMatcher | None = None,
        scorer: RuleScorer | None = None,
    ) -> None:
        self._analyzer = analyzer
        self._matcher = matcher if matcher is not None else SemanticMatcher()
        self._scorer = scorer if scorer is not None else RuleScorer()

    def _get_analyzer(self) -> SentimentAnalyzer:
        if self._analyzer is None:
            self._analyzer = partial(
                analyze_targeted_sentiment,
                matcher=self._matcher,
                scorer=self._scorer,
            )
        return self._analyzer

    async def run(
        self,
        data: Document,
        context: PipelineContext | None = None,
    ) -> Document:
        signal_data = data.metadata.get("investment_signal")
        if not isinstance(signal_data, dict):
            raise TypeError(_NO_SIGNAL_MESSAGE)
        signal = InvestmentSignal.model_validate(signal_data)
        result = self._get_analyzer()(data, signal)
        result_data = result.model_dump(mode="json")
        data.metadata["targeted_sentiment"] = result_data
        if context is not None:
            context["targeted_sentiment"] = result_data
        return data

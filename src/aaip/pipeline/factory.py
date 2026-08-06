"""Factory for the default AAIP document pipeline."""

from __future__ import annotations

from .base import Pipeline
from .finbert_sentiment_stage import FinBERTSentimentStage
from .llm_extraction_stage import LLMExtractionStage
from .statistics_stage import StatisticsStage


def build_document_pipeline() -> Pipeline:
    """Build the LLM-first document pipeline."""
    return Pipeline(
        [
            LLMExtractionStage(),
            FinBERTSentimentStage(),
            StatisticsStage(),
        ]
    )

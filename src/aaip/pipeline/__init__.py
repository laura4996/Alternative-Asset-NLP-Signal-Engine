"""Data-pipeline orchestration layer.

The current pipeline is intentionally minimal: LLM extraction, targeted
FinBERT sentiment, and a lightweight statistics stage.
"""

from .base import BasePipelineStage, Pipeline, PipelineContext
from .factory import build_document_pipeline
from .finbert_sentiment_stage import FinBERTSentimentStage
from .llm_extraction_stage import LLMExtractionStage
from .statistics_stage import StatisticsStage

__all__ = [
    "BasePipelineStage",
    "FinBERTSentimentStage",
    "LLMExtractionStage",
    "Pipeline",
    "PipelineContext",
    "StatisticsStage",
    "build_document_pipeline",
]

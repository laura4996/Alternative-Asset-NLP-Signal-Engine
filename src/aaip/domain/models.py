"""Shared domain entities representing core business concepts."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum, auto
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

# -- Enumerations -------------------------------------------------


class AssetClass(StrEnum):
    """Alternative asset categories."""

    PRIVATE_EQUITY = auto()
    VENTURE_CAPITAL = auto()
    REAL_ESTATE = auto()
    HEDGE_FUND = auto()
    INFRASTRUCTURE = auto()
    NATURAL_RESOURCES = auto()
    CREDIT = auto()
    COLLECTIBLES = auto()
    CRYPTOCURRENCY = auto()
    OTHER = auto()


class AssetStatus(StrEnum):
    """Lifecycle status of an asset."""

    ACTIVE = auto()
    INACTIVE = auto()
    PENDING = auto()
    ARCHIVED = auto()


class DataSourceType(StrEnum):
    """Supported external data-source types."""

    RSS = auto()
    HANSHENG = auto()
    PDF = auto()
    API = auto()
    SCRAPER = auto()
    CUSTOM = auto()


# -- Entities -----------------------------------------------------


class DataSource(BaseModel):
    """Metadata about an external data source."""

    id: UUID = Field(default_factory=uuid4)
    name: str
    source_type: DataSourceType
    enabled: bool = True
    config: dict[str, object] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class Asset(BaseModel):
    """A tracked alternative asset."""

    id: UUID = Field(default_factory=uuid4)
    name: str
    asset_class: AssetClass
    status: AssetStatus = AssetStatus.PENDING
    description: str = ""
    metadata: dict[str, object] = Field(default_factory=dict)
    source: DataSource | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class Report(BaseModel):
    """An analytical report generated for an asset."""

    id: UUID = Field(default_factory=uuid4)
    title: str
    asset_id: UUID
    summary: str = ""
    content: str = ""
    tags: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: dict[str, object] = Field(default_factory=dict)


class Document(BaseModel):
    """Standardized data object returned by all connectors.

    Every connector normalises its output into this shape so downstream
    pipeline stages do not depend on the source-specific schema.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    source: str = ""
    source_type: str = ""
    title: str = ""
    content: str = ""
    url: str | None = None
    author: str | None = None
    published_at: datetime | None = None
    language: str = "unknown"
    metadata: dict[str, object] = Field(default_factory=dict)
    raw: dict[str, object] = Field(default_factory=dict)


class InvestmentSignal(BaseModel):
    """Structured alternative-asset signals extracted from a document."""

    region: list[str] = Field(default_factory=list)
    industry: list[str] = Field(default_factory=list)
    asset: list[str] = Field(default_factory=list)
    entity: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


class SentimentLabel(StrEnum):
    """Three-way sentiment label produced by FinBERT."""

    POSITIVE = "Positive"
    NEUTRAL = "Neutral"
    NEGATIVE = "Negative"


class Recommendation(StrEnum):
    """Deterministic overall investment recommendation."""

    BULLISH = "Bullish"
    SLIGHTLY_BULLISH = "Slightly Bullish"
    NEUTRAL = "Neutral"
    SLIGHTLY_BEARISH = "Slightly Bearish"
    BEARISH = "Bearish"


class MentionSentiment(BaseModel):
    """Level 1: one FinBERT result per extracted signal."""

    matched_text: str
    normalized_value: str
    category: str
    context_window: str
    sentiment_label: SentimentLabel
    sentiment_score: float
    confidence: float
    model: str
    matched_event: str | None = None
    matched_alias: str | None = None
    semantic_similarity: float | None = None
    rule_score: float = 0.0
    rule_polarity: str | None = None
    final_score: float = 0.0


class EntitySentimentAggregate(BaseModel):
    """Level 2: mentions aggregated by normalized value."""

    entity: str
    category: str
    mention_count: int
    average_sentiment: float
    positive_count: int
    neutral_count: int
    negative_count: int
    representative_context: str


class CategorySentimentAggregate(BaseModel):
    """Level 3: mention sentiment aggregated by signal category."""

    category: str
    average_sentiment: float
    trend: SentimentLabel
    top_positive_entities: list[str] = Field(default_factory=list)
    top_negative_entities: list[str] = Field(default_factory=list)


class DocumentOverallSentiment(BaseModel):
    """Level 4: mention-frequency-weighted document sentiment."""

    weighted_score: float
    label: SentimentLabel


class SentimentInsightSummary(BaseModel):
    """Level 5: deterministic, LLM-free insight summary."""

    key_positive_driver: str | None = None
    key_negative_driver: str | None = None
    conflicting_signals: list[str] = Field(default_factory=list)
    recommendation: Recommendation


class TargetedSentimentResult(BaseModel):
    """Complete five-level targeted-sentiment analysis of one document."""

    mentions: list[MentionSentiment] = Field(default_factory=list)
    entity_aggregation: list[EntitySentimentAggregate] = Field(default_factory=list)
    category_aggregation: list[CategorySentimentAggregate] = Field(default_factory=list)
    document_overall: DocumentOverallSentiment
    insight_summary: SentimentInsightSummary


class EventContribution(BaseModel):
    """One event's contribution to an asset-level investment signal."""

    event: str
    rule_score: float
    finbert_score: float
    fusion_score: float
    contribution_weight: float
    semantic_similarity: float | None = None
    matched_alias: str | None = None
    sentence_window: str = ""


class AlphaExposure(BaseModel):
    """Aggregated contribution weight for one alpha type."""

    alpha_type: str
    contribution_weight: float


class CategorySignal(BaseModel):
    """Event-driven investment signal for one extracted category value."""

    category: str
    value: str
    fusion_score: float
    affected_events: list[str] = Field(default_factory=list)
    alpha_types: list[str] = Field(default_factory=list)
    alpha_exposure: list[AlphaExposure] = Field(default_factory=list)
    event_contributions: list[EventContribution] = Field(default_factory=list)
    signal_confidence: float = 0.0
    signal_label: str = "Neutral"

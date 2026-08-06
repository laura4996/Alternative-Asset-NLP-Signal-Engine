"""Tests for the document pipeline."""

from __future__ import annotations

import json
from functools import partial

from aaip.domain.models import Document, SentimentLabel
from aaip.nlp.llm_extractor import LLMInformationExtractor
from aaip.nlp.targeted_sentiment import FinBERTPrediction, analyze
from aaip.pipeline import (
    FinBERTSentimentStage,
    LLMExtractionStage,
    Pipeline,
    StatisticsStage,
    build_document_pipeline,
)
from tests.fakes import FakeFinBERT, FakeLLM

_POSITIVE_SCORE = 0.86


def test_document_pipeline_is_built() -> None:
    assert isinstance(build_document_pipeline(), Pipeline)


async def test_document_pipeline_runs_with_stub_llm() -> None:
    llm = FakeLLM(
        response=json.dumps(
            {
                "region": ["全国"],
                "industry": ["金融"],
                "asset": ["ABS"],
                "entity": ["央企"],
                "event": ["发债"],
                "keywords": ["专项债"],
            },
            ensure_ascii=False,
        )
    )
    extractor = LLMInformationExtractor(llm=llm)
    pipeline = Pipeline(
        [
            LLMExtractionStage(extractor=extractor),
            StatisticsStage(),
        ]
    )

    doc = Document(title="Test", content="Alternative asset news.")
    result = await pipeline.execute(doc)

    assert result is doc
    assert result.metadata["investment_signal"] == {
        "region": ["全国"],
        "industry": ["金融"],
        "asset": ["ABS"],
        "entity": ["央企"],
        "keywords": ["专项债"],
    }


async def test_pipeline_runs_targeted_sentiment_stage() -> None:
    doc = Document(title="Test", content="PPP is strong.", language="en")
    doc.metadata["investment_signal"] = {
        "region": [],
        "industry": [],
        "asset": ["PPP"],
        "entity": [],
        "keywords": [],
    }
    fake = FakeFinBERT([FinBERTPrediction(SentimentLabel.POSITIVE, 0.86, 0.86)])
    stage = FinBERTSentimentStage(analyzer=partial(analyze, finbert=fake))

    result = await stage.run(doc)

    sentiment = result.metadata["targeted_sentiment"]
    assert sentiment["mentions"][0]["matched_text"] == "PPP"
    assert sentiment["mentions"][0]["sentiment_score"] == _POSITIVE_SCORE
    assert sentiment["document_overall"]["label"] == "Positive"

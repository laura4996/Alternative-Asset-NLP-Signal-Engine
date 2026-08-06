"""Tests for the LLM investment-signal extractor."""

from __future__ import annotations

import json

import pytest

from aaip.domain.models import Document
from aaip.nlp.llm_extractor import LLMExtractionError, LLMInformationExtractor
from tests.fakes import FakeLLM


async def test_extract_discards_values_outside_vocabulary() -> None:
    llm = FakeLLM(
        response=json.dumps(
            {
                "region": ["全国", "全国", "长三角", "未知区域"],
                "industry": ["新能源", "not-a-category"],
                "asset": ["REIT", "ABS", "不存在"],
                "entity": ["央企"],
                "event": ["发债", "融资"],
                "keywords": ["城投", "专项债", "城投"],
            },
            ensure_ascii=False,
        )
    )
    extractor = LLMInformationExtractor(llm=llm)

    signal = await extractor.extract(
        Document(title="Test", content="Article body", language="zh")
    )

    assert signal.region == ["全国", "长三角"]
    assert signal.industry == ["新能源"]
    assert signal.asset == ["ABS"]
    assert signal.entity == ["央企"]
    assert signal.keywords == ["城投", "专项债"]


async def test_extract_handles_fenced_json() -> None:
    llm = FakeLLM(
        response=(
            '```json\n'
            '{"region":["华东"],"industry":[],"asset":[],"entity":[],'
            '"event":[],"keywords":[]}\n'
            '```'
        )
    )
    extractor = LLMInformationExtractor(llm=llm)

    signal = await extractor.extract(Document(title="T", content="C"))

    assert signal.region == ["华东"]
    assert signal.industry == []


async def test_extract_returns_empty_signal_for_empty_object() -> None:
    extractor = LLMInformationExtractor(llm=FakeLLM(response="{}"))

    signal = await extractor.extract(Document(title="T", content="C"))

    assert signal.model_dump() == {
        "region": [],
        "industry": [],
        "asset": [],
        "entity": [],
        "keywords": [],
    }


async def test_extract_rejects_non_json_response() -> None:
    extractor = LLMInformationExtractor(llm=FakeLLM(response="Sorry, no JSON."))

    with pytest.raises(LLMExtractionError):
        await extractor.extract(Document(title="T", content="C"))


async def test_prompt_contains_schema_and_controlled_vocabulary() -> None:
    extractor = LLMInformationExtractor(llm=FakeLLM(response="{}"))

    prompt = extractor.build_prompt(
        Document(title="Title", content="Body", language="zh")
    )

    assert '"region"' in prompt
    assert "私募股权基金" in prompt
    assert "化债" in prompt
    assert "Title: Title" in prompt
    assert '"event"' not in prompt

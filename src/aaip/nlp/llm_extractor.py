"""LLM-powered investment-signal extraction with controlled vocabulary."""

# ruff: noqa: EM102, TRY003

from __future__ import annotations

import json
import re
from pathlib import Path
from string import Template
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from ..application.ports import LLMPort
from ..domain.models import Document, InvestmentSignal
from ..llm.deepseek import DeepSeekClient

_PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
_SYSTEM_TEMPLATE_PATH = _PROMPT_DIR / "extraction_system.txt"
_USER_TEMPLATE_PATH = _PROMPT_DIR / "extraction_user.txt"
_VOCABULARY_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "llm_vocabulary.yaml"
)
_FIELD_ORDER = ("region", "industry", "asset", "entity", "keywords")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class LLMExtractionError(RuntimeError):
    """Raised when the LLM response cannot be parsed into an InvestmentSignal."""


def _build_signal_schema(vocabulary: dict[str, list[str]]) -> type[BaseModel]:
    """Build a Pydantic schema that discards values outside the vocabulary."""
    allowed = {field: set(values) for field, values in vocabulary.items()}

    class SignalSchema(BaseModel):
        region: list[str] = Field(default_factory=list)
        industry: list[str] = Field(default_factory=list)
        asset: list[str] = Field(default_factory=list)
        entity: list[str] = Field(default_factory=list)
        keywords: list[str] = Field(default_factory=list)

        @field_validator(*_FIELD_ORDER)
        @classmethod
        def discard_invalid(cls, values: list[str], info: ValidationInfo) -> list[str]:
            allowed_values = allowed[info.field_name]
            return list(dict.fromkeys(v for v in values if v in allowed_values))

    return SignalSchema


class LLMInformationExtractor:
    """Extract alternative-asset investment signals from a :class:`Document`."""

    def __init__(
        self,
        llm: LLMPort | None = None,
        system_template: str | Path | None = None,
        user_template: str | Path | None = None,
        vocabulary_path: str | Path | None = None,
    ) -> None:
        self._llm = llm if llm is not None else DeepSeekClient.from_settings()
        self._system_template = Path(system_template or _SYSTEM_TEMPLATE_PATH)
        self._user_template = Path(user_template or _USER_TEMPLATE_PATH)
        self._vocabulary_path = Path(vocabulary_path or _VOCABULARY_PATH)
        self._vocabulary = self._load_vocabulary()
        self._schema = _build_signal_schema(self._vocabulary)

    async def extract(self, doc: Document) -> InvestmentSignal:
        """Run extraction and return a validated, deduplicated signal."""
        response = await self._llm.generate(
            prompt=self.build_prompt(doc),
            system_prompt=self._read_template(self._system_template),
        )
        data = self._parse_json(response)
        return self._to_signal(data)

    def build_prompt(self, doc: Document) -> str:
        """Render the editable user prompt template for a document."""
        template = self._read_template(self._user_template)
        vocabulary_yaml = yaml.safe_dump(
            {field: self._vocabulary[field] for field in _FIELD_ORDER},
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        ).strip()
        return Template(template).substitute(
            controlled_vocabulary=vocabulary_yaml,
            title=doc.title or "",
            language=doc.language or "unknown",
            content=doc.content or "",
        )

    async def close(self) -> None:
        """Close the underlying LLM client when it owns resources."""
        close = getattr(self._llm, "close", None)
        if close is not None:
            await close()

    def _load_vocabulary(self) -> dict[str, list[str]]:
        with self._vocabulary_path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return {field: list(data.get(field) or []) for field in _FIELD_ORDER}

    @staticmethod
    def _read_template(path: Path) -> str:
        return path.read_text(encoding="utf-8").strip()

    @staticmethod
    def _parse_json(response: str) -> dict[str, Any]:
        text = response.strip()
        fence = _JSON_FENCE_RE.search(text)
        if fence:
            text = fence.group(1).strip()
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise LLMExtractionError(
                f"LLM response contains no JSON object: {response[:300]!r}"
            )
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMExtractionError(
                f"Invalid JSON from LLM: {response[:300]!r}"
            ) from exc
        if not isinstance(data, dict):
            raise LLMExtractionError(
                f"LLM JSON is not an object: {response[:300]!r}"
            )
        return data

    def _to_signal(self, data: dict[str, Any]) -> InvestmentSignal:
        validated = self._schema.model_validate(data)
        return InvestmentSignal(**validated.model_dump())

"""LLM information-extraction stage for the document pipeline."""

from __future__ import annotations

from ..domain.models import Document
from ..nlp.llm_extractor import LLMInformationExtractor
from .base import BasePipelineStage, PipelineContext


class LLMExtractionStage(BasePipelineStage):
    """Extract structured investment signals and attach them to the document."""

    def __init__(self, extractor: LLMInformationExtractor | None = None) -> None:
        self._extractor = extractor

    def _get_extractor(self) -> LLMInformationExtractor:
        if self._extractor is None:
            self._extractor = LLMInformationExtractor()
        return self._extractor

    async def run(
        self,
        data: Document,
        context: PipelineContext | None = None,
    ) -> Document:
        signal = await self._get_extractor().extract(data)
        signal_data = signal.model_dump()
        data.metadata["investment_signal"] = signal_data
        if context is not None:
            context["llm_extraction"] = signal_data
        return data

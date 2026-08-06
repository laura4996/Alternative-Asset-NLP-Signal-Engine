"""Statistics stage for the document pipeline."""

from __future__ import annotations

from ..domain.models import Document
from .base import BasePipelineStage, PipelineContext


class StatisticsStage(BasePipelineStage):
    """Collect lightweight pipeline statistics."""

    async def run(
        self,
        data: Document,
        context: PipelineContext | None = None,
    ) -> Document:
        if context is not None:
            current = context.get("statistics", {})
            document_count = int(current.get("documents", 0)) + 1
            context["statistics"] = {"documents": document_count}
        return data

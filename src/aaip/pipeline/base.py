"""Pipeline orchestration primitives."""

# ruff: noqa: ANN401

from __future__ import annotations

import abc
from typing import Any

from ..application.ports import PipelinePort


class PipelineContext(dict[str, Any]):
    """Mutable context passed through pipeline stages.

    Stages can read from and write to this dict to share
    intermediate results without tight coupling.
    """


class BasePipelineStage(PipelinePort):
    """Abstract stage chained in a ``Pipeline``."""

    @abc.abstractmethod
    async def run(self, data: Any, context: PipelineContext | None = None) -> Any:
        ...


class Pipeline:
    """Ordered sequence of pipeline stages."""

    def __init__(self, stages: list[BasePipelineStage] | None = None) -> None:
        self._stages: list[BasePipelineStage] = stages or []

    def add_stage(self, stage: BasePipelineStage) -> None:
        self._stages.append(stage)

    async def execute(self, initial_data: Any = None) -> Any:
        context: PipelineContext = PipelineContext()
        data = initial_data
        for stage in self._stages:
            data = await stage.run(data, context=context)
        return data

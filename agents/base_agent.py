"""Base agent contract and shared pipeline context for RESQ-AI."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from config.settings import AppConfig, DisasterType
from models.schemas import (
    AgentExecutionTrace,
    DamageAssessmentOutput,
    EmergencyResponseOutput,
    GeospatialReasoningOutput,
    ImageInterpretationOutput,
    MediaInput,
    RiskPrioritisationOutput,
)


@dataclass
class PipelineContext:
    """Shared mutable state passed sequentially through the 5-agent pipeline."""

    media: MediaInput
    config: AppConfig
    disaster_type: DisasterType = DisasterType.FLOOD
    interpretation: ImageInterpretationOutput | None = None
    damage: DamageAssessmentOutput | None = None
    geospatial: GeospatialReasoningOutput | None = None
    risk: RiskPrioritisationOutput | None = None
    response: EmergencyResponseOutput | None = None
    traces: list[AgentExecutionTrace] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """Abstract base class for all specialized RESQ-AI agents."""

    name: str = "BaseAgent"
    responsibility: str = ""

    @abstractmethod
    def run(self, context: PipelineContext) -> None:
        """Execute this agent's reasoning step and populate `context`."""
        raise NotImplementedError

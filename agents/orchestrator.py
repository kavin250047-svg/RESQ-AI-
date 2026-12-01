"""Central Multi-Agent Orchestrator for RESQ-AI."""

from __future__ import annotations

import time

from agents.base_agent import BaseAgent, PipelineContext
from agents.damage_assessment_agent import DamageAssessmentAgent
from agents.emergency_response_agent import EmergencyResponsePlanningAgent
from agents.geospatial_reasoning_agent import GeospatialReasoningAgent
from agents.image_interpretation_agent import ImageInterpretationAgent
from agents.risk_prioritisation_agent import RiskPrioritisationAgent
from config.settings import AppConfig, DisasterType
from models.schemas import AgentExecutionTrace, AssessmentPipelineResult, MediaInput
from services.gemini_service import GeminiService
from services.geo_service import GeoService
from services.vision_service import VisionService
from services.weather_service import WeatherService
from utils.logger import get_logger

logger = get_logger("resq_ai.orchestrator")


class DisasterOrchestrator:
    """Coordinates the 5 specialized agents sequentially on each MediaInput."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.vision_service = VisionService(config)
        self.gemini_service = GeminiService(config)
        self.geo_service = GeoService(config)
        self.weather_service = WeatherService()

        self.agents: list[BaseAgent] = [
            ImageInterpretationAgent(self.vision_service),
            DamageAssessmentAgent(self.gemini_service),
            GeospatialReasoningAgent(self.geo_service, self.weather_service),
            RiskPrioritisationAgent(),
            EmergencyResponsePlanningAgent(),
        ]

    def process_item(
        self,
        media: MediaInput,
        disaster_type: DisasterType = DisasterType.FLOOD,
    ) -> AssessmentPipelineResult:
        """Run all 5 agents for a single media/telemetry item and return unified results."""
        ctx = PipelineContext(media=media, config=self.config, disaster_type=disaster_type)
        logger.info("Starting pipeline for item=%s (%s)", media.item_id, media.filename)

        for agent in self.agents:
            t0 = time.perf_counter()
            try:
                agent.run(ctx)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ctx.traces.append(
                    AgentExecutionTrace(
                        agent_name=agent.name,
                        status="completed",
                        duration_ms=elapsed_ms,
                        message="Completed successfully",
                    )
                )
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                logger.exception("Agent %s failed on %s: %s", agent.name, media.item_id, exc)
                ctx.traces.append(
                    AgentExecutionTrace(
                        agent_name=agent.name,
                        status="failed",
                        duration_ms=elapsed_ms,
                        message=str(exc),
                    )
                )
                raise

        assert ctx.interpretation is not None
        assert ctx.damage is not None
        assert ctx.geospatial is not None
        assert ctx.risk is not None
        assert ctx.response is not None

        return AssessmentPipelineResult(
            media=media,
            disaster_type=disaster_type.value,
            interpretation=ctx.interpretation,
            damage=ctx.damage,
            geospatial=ctx.geospatial,
            risk=ctx.risk,
            response=ctx.response,
            traces=ctx.traces,
            is_simulated=self.config.mock_mode,
        )

    def process_batch(
        self,
        items: list[MediaInput],
        disaster_type: DisasterType = DisasterType.FLOOD,
    ) -> list[AssessmentPipelineResult]:
        """Process a batch of MediaInput items, continuing gracefully if one fails."""
        results: list[AssessmentPipelineResult] = []
        for item in items:
            try:
                results.append(self.process_item(item, disaster_type=disaster_type))
            except Exception as exc:
                logger.error("Skipping item %s due to pipeline error: %s", item.item_id, exc)
        return results

"""Agent 2: Damage Assessment Agent.

Evaluates floodwater extent, exposed structures/vehicles, and optional Gemini cues
to classify infrastructure damage and articulate confidence limitations.
"""

from __future__ import annotations

from agents.base_agent import BaseAgent, PipelineContext
from models.schemas import DamageAssessmentOutput, DamageLevel
from services.gemini_service import GeminiService


class DamageAssessmentAgent(BaseAgent):
    name = "Damage Assessment Agent"
    responsibility = "Classify visible flood/infrastructure damage and explain confidence limits."

    def __init__(self, gemini_service: GeminiService) -> None:
        self.gemini = gemini_service

    def run(self, context: PipelineContext) -> None:
        interp = context.interpretation
        if interp is None:
            raise ValueError("ImageInterpretationOutput is required before DamageAssessmentAgent.")

        water_pct = interp.water_coverage_pct
        buildings = interp.class_counts.get("building", 0)
        vehicles = interp.class_counts.get("vehicle", 0)
        people = interp.class_counts.get("person", 0)
        road_blocked_flag = bool(context.media.metadata.get("road_blocked", False))

        # Weighted damage score (0-100)
        score = min(
            100.0,
            (water_pct * 0.65)
            + (min(buildings, 5) * 3.5)
            + (min(vehicles, 4) * 3.0)
            + (12.0 if road_blocked_flag else 0.0),
        )
        score = round(score, 1)

        if score >= 75:
            level = DamageLevel.CRITICAL
        elif score >= 58:
            level = DamageLevel.SEVERE
        elif score >= 40:
            level = DamageLevel.MODERATE
        elif score >= 20:
            level = DamageLevel.MINOR
        else:
            level = DamageLevel.MINIMAL

        indicators: list[str] = []
        if water_pct >= 60:
            indicators.append(f"Extensive surface inundation ({water_pct:.1f}% floodwater coverage)")
        elif water_pct >= 30:
            indicators.append(f"Moderate standing floodwater ({water_pct:.1f}% coverage)")
        else:
            indicators.append(f"Localized waterlogging ({water_pct:.1f}% coverage)")

        if buildings > 0 and water_pct >= 45:
            indicators.append(f"Ground-floor inundation risk across {buildings} detected structure(s)")
        if vehicles > 0 and water_pct >= 40:
            indicators.append(f"{vehicles} vehicle(s) potentially stranded or submerged")
        if people > 0:
            indicators.append(f"{people} person(s) visible in affected perimeter")
        if road_blocked_flag:
            indicators.append("Field report indicates road blockage")

        gemini_note = ""
        if self.gemini.is_live_ready and context.media.image_bytes:
            prompt = (
                "You are a flood disaster damage assessor. Briefly list visible infrastructure "
                f"damage indicators for {context.media.location_label}. "
                f"Estimated water coverage: {water_pct}%."
            )
            res = self.gemini.analyze_disaster_context(prompt, context.media.image_bytes)
            if res.get("live_api_called"):
                gemini_note = f" Gemini Vision insight: {res.get('text', '').strip()[:240]}"

        explanation = (
            f"Classified as {level.value} damage (score {score}/100) based on "
            f"{water_pct:.1f}% estimated inundation and {buildings + vehicles} exposed assets."
            f"{gemini_note}"
        )

        confidence = 0.78 if context.media.media_type != "csv_record" else 0.66
        limitations = (
            "Mock Mode / heuristic CV cannot verify structural foundation integrity, "
            "subsurface water depth, or indoor occupancy from overhead RGB imagery alone."
        )

        context.damage = DamageAssessmentOutput(
            item_id=context.media.item_id,
            damage_level=level,
            damage_score=score,
            indicators=indicators,
            explanation=explanation,
            confidence=confidence,
            confidence_limitations=limitations,
            is_simulated=context.config.mock_mode,
        )

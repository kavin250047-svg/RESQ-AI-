"""Agent 4: Risk Prioritisation Agent.

Synthesizes damage severity, human/asset exposure, and route accessibility into
High / Medium / Low priority with transparent factor breakdown.
"""

from __future__ import annotations

from agents.base_agent import BaseAgent, PipelineContext
from models.schemas import AccessibilityStatus, PriorityLevel, RiskPrioritisationOutput


class RiskPrioritisationAgent(BaseAgent):
    name = "Risk Prioritisation Agent"
    responsibility = "Score and categorize zones into High, Medium, or Low rescue priority."

    def run(self, context: PipelineContext) -> None:
        interp = context.interpretation
        damage = context.damage
        geo = context.geospatial
        if interp is None or damage is None or geo is None:
            raise ValueError("Prior agent outputs missing for RiskPrioritisationAgent.")

        people = interp.class_counts.get("person", 0)
        vehicles = interp.class_counts.get("vehicle", 0)
        buildings = interp.class_counts.get("building", 0)
        exposure_count = people + vehicles + buildings

        # Factor 1: Damage severity (0-45 pts)
        damage_pts = round(damage.damage_score * 0.45, 1)

        # Factor 2: Human & asset exposure (0-35 pts; people weighted highest)
        exposure_pts = round(min(35.0, (people * 5.0) + (vehicles * 2.5) + (buildings * 1.5)), 1)

        # Factor 3: Access isolation penalty (0-20 pts)
        access_map = {
            AccessibilityStatus.INACCESSIBLE: 20.0,
            AccessibilityStatus.PARTIALLY_BLOCKED: 12.0,
            AccessibilityStatus.UNKNOWN: 10.0,
            AccessibilityStatus.ACCESSIBLE: 3.0,
        }
        access_pts = access_map.get(geo.accessibility, 10.0)

        total_score = round(min(100.0, damage_pts + exposure_pts + access_pts), 1)

        if total_score >= 65.0 or (people >= 4 and damage.damage_score >= 55.0):
            priority = PriorityLevel.HIGH
        elif total_score >= 40.0:
            priority = PriorityLevel.MEDIUM
        else:
            priority = PriorityLevel.LOW

        rationale = (
            f"Assigned {priority.value} Priority (score {total_score}/100): "
            f"{damage.damage_level.value} damage ({damage_pts} pts), "
            f"{people} visible person(s) & {vehicles + buildings} assets ({exposure_pts} pts), "
            f"and {geo.accessibility.value} access ({access_pts} pts)."
        )

        context.risk = RiskPrioritisationOutput(
            item_id=context.media.item_id,
            priority=priority,
            priority_score=total_score,
            exposure_count=exposure_count,
            rationale=rationale,
            factors={
                "damage_weight": damage_pts,
                "exposure_weight": exposure_pts,
                "accessibility_weight": access_pts,
            },
            is_simulated=context.config.mock_mode,
        )

"""Agent 5: Emergency Response Planning Agent.

Generates actionable rescue resource allocations, equipment lists, and route guidance
clearly labelled as AI-generated decision support, not verified emergency instructions.
"""

from __future__ import annotations

from agents.base_agent import BaseAgent, PipelineContext
from models.schemas import AccessibilityStatus, EmergencyResponseOutput, PriorityLevel

DECISION_SUPPORT_DISCLAIMER = (
    "AI-GENERATED DECISION SUPPORT (SIMULATED / MOCK MODE): These recommendations are "
    "advisory only and are NOT verified emergency instructions. Confirm with local disaster "
    "management authorities and field commanders before dispatch."
)


class EmergencyResponsePlanningAgent(BaseAgent):
    name = "Emergency Response Planning Agent"
    responsibility = "Recommend rescue teams, equipment, supplies, and safe access routes."

    def run(self, context: PipelineContext) -> None:
        risk = context.risk
        geo = context.geospatial
        interp = context.interpretation
        if risk is None or geo is None or interp is None:
            raise ValueError("Prior agent outputs missing for EmergencyResponsePlanningAgent.")

        people = interp.class_counts.get("person", 0)
        teams: list[str] = []
        equipment: list[str] = []
        supplies: list[str] = []
        actions: list[str] = []

        if risk.priority == PriorityLevel.HIGH:
            teams.extend(["NDRF Swift-Water Rescue Unit", "Emergency Medical Triage Team"])
            equipment.extend(["Inflatable Motorised Rescue Boats", "Thermal UAV Recon Drone", "Life Jackets & Throw Bags"])
            supplies.extend(["Trauma & First-Aid Kits", "Potable Water & Ready-to-Eat Rations", "Emergency Solar Lanterns"])
            actions.append(f"Immediate dispatch: prioritize evacuation of {max(1, people)} visible person(s).")
            actions.append("Establish forward staging point at nearest dry elevation.")
        elif risk.priority == PriorityLevel.MEDIUM:
            teams.extend(["State Disaster Response Squad", "Civilian Evacuation Support Team"])
            equipment.extend(["High-Clearance 4x4 Utility Truck", "Portable Dewatering Pump", "VHF Radio Relay"])
            supplies.extend(["Drinking Water Packs", "Hygiene & Medical Kits"])
            actions.append("Deploy reconnaissance and prepare staged evacuation if water rises.")
        else:
            teams.append("Local Municipal Assessment Patrol")
            equipment.extend(["Standard Patrol Vehicle", "Water-Level Gauge"])
            supplies.extend(["Basic First-Aid Kit"])
            actions.append("Monitor water drainage and keep route clear for emergency corridors.")

        if geo.accessibility == AccessibilityStatus.INACCESSIBLE:
            route_guidance = (
                "Wheeled access blocked. Approach via shallow-draft rescue boat or UAV/helicopter drop."
            )
        elif geo.accessibility == AccessibilityStatus.PARTIALLY_BLOCKED:
            route_guidance = (
                "Use high-clearance 4x4 vehicles only; avoid low-lying underpasses."
            )
        elif geo.accessibility == AccessibilityStatus.UNKNOWN:
            route_guidance = (
                "GPS coordinates unavailable. Obtain field GPS pin before routing ground teams."
            )
        else:
            route_guidance = "Ground corridors appear passable for standard emergency vehicles."

        if geo.nearest_facilities:
            nearest = geo.nearest_facilities[0]
            route_guidance += f" Nearest staging/facility: {nearest.name} ({nearest.distance_km} km)."

        context.response = EmergencyResponseOutput(
            item_id=context.media.item_id,
            recommended_teams=teams,
            recommended_equipment=equipment,
            recommended_supplies=supplies,
            action_plan=actions,
            route_guidance=route_guidance,
            decision_support_disclaimer=DECISION_SUPPORT_DISCLAIMER,
            is_simulated=context.config.mock_mode,
        )

"""Typed domain models for RESQ-AI agents, detections, geospatial data, and reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class DamageLevel(str, Enum):
    CRITICAL = "Critical"
    SEVERE = "Severe"
    MODERATE = "Moderate"
    MINOR = "Minor"
    MINIMAL = "Minimal"


class PriorityLevel(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class AccessibilityStatus(str, Enum):
    ACCESSIBLE = "Accessible"
    PARTIALLY_BLOCKED = "Partially Blocked"
    INACCESSIBLE = "Inaccessible"
    UNKNOWN = "Unknown (No GPS)"


@dataclass
class BoundingBox:
    """Normalized or pixel bounding box for a detected object."""

    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "label": self.label,
            "confidence": round(self.confidence, 4),
        }


@dataclass
class MediaInput:
    """Validated input item (image, video keyframe, or CSV zone record)."""

    item_id: str
    filename: str
    media_type: str  # "image", "video", "csv_record"
    source_tag: str = "uploaded"  # "uploaded" or "demo_sample"
    latitude: float | None = None
    longitude: float | None = None
    altitude_m: float | None = None
    constellation: str | None = None
    location_label: str = "Unspecified Location"
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    image_bytes: bytes | None = None
    video_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectionRecord:
    """Single object/feature detection record."""

    detection_id: str
    item_id: str
    filename: str
    object_class: str
    confidence: float
    bbox: BoundingBox | None
    latitude: float | None
    longitude: float | None
    is_simulated: bool = True
    frame_index: int | None = None

    def to_flat_dict(self) -> dict[str, Any]:
        return {
            "detection_id": self.detection_id,
            "item_id": self.item_id,
            "filename": self.filename,
            "object_class": self.object_class,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox.to_dict() if self.bbox else None,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "frame_index": self.frame_index,
            "is_simulated": self.is_simulated,
        }


@dataclass
class ImageInterpretationOutput:
    """Output from Agent 1: Image Interpretation Agent."""

    item_id: str
    filename: str
    detections: list[DetectionRecord]
    class_counts: dict[str, int]
    water_coverage_pct: float
    annotated_image_bytes: bytes | None
    frames_analysed: int
    summary: str
    is_simulated: bool = True
    cv_backend: str = "mock"


@dataclass
class DamageAssessmentOutput:
    """Output from Agent 2: Damage Assessment Agent."""

    item_id: str
    damage_level: DamageLevel
    damage_score: float  # 0-100
    indicators: list[str]
    explanation: str
    confidence: float
    confidence_limitations: str
    is_simulated: bool = True


@dataclass
class NearbyFacility:
    """Nearest emergency facility computed via Shapely/GeoPandas."""

    name: str
    facility_type: str
    latitude: float
    longitude: float
    distance_km: float


@dataclass
class GeospatialReasoningOutput:
    """Output from Agent 3: Geospatial Reasoning Agent."""

    item_id: str
    has_coordinates: bool
    latitude: float | None
    longitude: float | None
    coordinate_source: str
    accessibility: AccessibilityStatus
    nearest_facilities: list[NearbyFacility]
    road_status_notes: str
    is_simulated: bool = True
    weather_summary: str = "Unavailable"
    weather_alert: str = "Unavailable"
    rainfall_24h_mm: float = 0.0
    route_distance_km: float | None = None
    route_duration_min: float | None = None
    route_coords: list[tuple[float, float]] = field(default_factory=list)
    route_source: str = "Haversine"


@dataclass
class RiskPrioritisationOutput:
    """Output from Agent 4: Risk Prioritisation Agent."""

    item_id: str
    priority: PriorityLevel
    priority_score: float  # 0-100
    exposure_count: int
    rationale: str
    factors: dict[str, float]
    is_simulated: bool = True


@dataclass
class EmergencyResponseOutput:
    """Output from Agent 5: Emergency Response Planning Agent."""

    item_id: str
    recommended_teams: list[str]
    recommended_equipment: list[str]
    recommended_supplies: list[str]
    action_plan: list[str]
    route_guidance: str
    decision_support_disclaimer: str
    is_simulated: bool = True


@dataclass
class AgentExecutionTrace:
    """Trace entry for observability in the EOC dashboard."""

    agent_name: str
    status: str  # "completed", "warning", "failed"
    duration_ms: float
    message: str


@dataclass
class AssessmentPipelineResult:
    """Unified output for one assessed disaster media/data item."""

    media: MediaInput
    disaster_type: str
    interpretation: ImageInterpretationOutput
    damage: DamageAssessmentOutput
    geospatial: GeospatialReasoningOutput
    risk: RiskPrioritisationOutput
    response: EmergencyResponseOutput
    traces: list[AgentExecutionTrace] = field(default_factory=list)
    assessed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    is_simulated: bool = True

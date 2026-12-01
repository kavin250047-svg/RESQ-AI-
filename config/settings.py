"""Application configuration and environment management for RESQ-AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class DisasterType(str, Enum):
    """Supported disaster types; Flood is the primary focus with extensible hooks."""

    FLOOD = "flood"
    CYCLONE = "cyclone"
    EARTHQUAKE = "earthquake"
    LANDSLIDE = "landslide"


DISASTER_PROFILES: dict[DisasterType, dict[str, object]] = {
    DisasterType.FLOOD: {
        "label": "Flood Disaster Response",
        "active": True,
        "key_classes": ["person", "vehicle", "building", "flooded_area", "blocked_road"],
        "priority_resources": [
            "Swift-Water Rescue Boats",
            "UAV Thermal Recon Drones",
            "Emergency Medical Kits",
            "Potable Water & Ration Packs",
            "High-Clearance 4x4 Trucks",
        ],
    },
    DisasterType.CYCLONE: {
        "label": "Cyclone / Storm Surge (Extensible)",
        "active": False,
        "key_classes": ["person", "vehicle", "building", "debris", "downed_powerline"],
        "priority_resources": ["Heavy Debris Clearing", "Emergency Shelters", "Medical Teams"],
    },
    DisasterType.EARTHQUAKE: {
        "label": "Earthquake Urban Search & Rescue (Extensible)",
        "active": False,
        "key_classes": ["person", "vehicle", "collapsed_building", "road_crack"],
        "priority_resources": ["USAR Canine & Acoustic Units", "Heavy Lifting Cranes"],
    },
    DisasterType.LANDSLIDE: {
        "label": "Landslide & Slope Failure (Extensible)",
        "active": False,
        "key_classes": ["person", "vehicle", "building", "mudslide_zone", "blocked_road"],
        "priority_resources": ["Earthmoving Equipment", "Helicopter Airlift"],
    },
}


def _parse_bool(value: str | None, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppConfig:
    """Centralized runtime settings loaded safely from environment variables."""

    mock_mode: bool
    default_disaster: DisasterType
    log_level: str
    max_upload_mb: int
    gemini_api_key_configured: bool
    gemini_model: str
    google_maps_api_key_configured: bool
    cv_model_backend: str
    cv_confidence_threshold: float
    cv_video_frame_sample_rate: int

    @classmethod
    def from_env(cls) -> "AppConfig":
        raw_disaster = os.getenv("RESQ_DEFAULT_DISASTER", "flood").strip().lower()
        try:
            disaster = DisasterType(raw_disaster)
        except ValueError:
            disaster = DisasterType.FLOOD

        default_cv = "yolo" if (BASE_DIR / "models_weights" / "yolov8n.pt").exists() else "mock"

        return cls(
            mock_mode=_parse_bool(os.getenv("RESQ_MOCK_MODE"), default=False),
            default_disaster=disaster,
            log_level=os.getenv("RESQ_LOG_LEVEL", "INFO").upper(),
            max_upload_mb=max(5, int(os.getenv("RESQ_MAX_UPLOAD_MB", "100"))),
            gemini_api_key_configured=bool(os.getenv("GEMINI_API_KEY", "").strip()),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
            google_maps_api_key_configured=bool(os.getenv("GOOGLE_MAPS_API_KEY", "").strip()),
            cv_model_backend=os.getenv("CV_MODEL_BACKEND", default_cv).strip().lower(),
            cv_confidence_threshold=float(os.getenv("CV_CONFIDENCE_THRESHOLD", "0.35")),
            cv_video_frame_sample_rate=max(1, int(os.getenv("CV_VIDEO_FRAME_SAMPLE_RATE", "30"))),
        )


def get_secret(env_var: str) -> str | None:
    """Retrieve a secret from environment without caching it in config objects."""
    val = os.getenv(env_var, "").strip()
    return val if val else None

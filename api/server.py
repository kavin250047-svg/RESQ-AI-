"""FastAPI backend for the RESQ-AI Emergency Operations Centre (EOC) Web Application."""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from agents.orchestrator import DisasterOrchestrator
from config.settings import BASE_DIR, AppConfig, DisasterType
from models.schemas import AssessmentPipelineResult, MediaInput
from services.dataset_service import DatasetService
from services.disaster_feed_service import DisasterFeedService
from services.gnss_service import GNSSService, evaluate_positional_accuracy
from utils.exporters import (
    export_detections_csv,
    export_results_geojson,
    generate_markdown_report,
)
from utils.logger import get_logger
from utils.validators import (
    sanitize_filename,
    validate_coordinates,
    validate_csv_dataframe,
    validate_file_extension,
    validate_file_size,
)

logger = get_logger("resq_ai.api")

FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="RESQ-AI Emergency Operations Centre API",
    description="Agentic AI Disaster Assessment, Geospatial Reasoning & Emergency Response Platform",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Shared runtime state
_CONFIG = AppConfig.from_env()
_ORCHESTRATOR = DisasterOrchestrator(_CONFIG)
_DATASET_SVC = DatasetService()
_GNSS_SVC = GNSSService()
_FEED_SVC = DisasterFeedService()
_LATEST_RESULTS: list[AssessmentPipelineResult] = []
_FLOODNET_CACHE: dict[str, dict[str, Any]] = {}


def _serialize_result(res: AssessmentPipelineResult) -> dict[str, Any]:
    """Convert AssessmentPipelineResult into clean JSON-serializable dict for the frontend."""
    img_b64 = (
        base64.b64encode(res.interpretation.annotated_image_bytes).decode("ascii")
        if res.interpretation.annotated_image_bytes
        else None
    )
    return {
        "item_id": res.media.item_id,
        "filename": res.media.filename,
        "media_type": res.media.media_type,
        "source_tag": res.media.source_tag,
        "location_label": res.media.location_label,
        "disaster_type": res.disaster_type,
        "assessed_at": res.assessed_at,
        "is_simulated": res.is_simulated,
        "interpretation": {
            "cv_backend": res.interpretation.cv_backend,
            "is_simulated": res.interpretation.is_simulated,
            "frames_analysed": res.interpretation.frames_analysed,
            "water_coverage_pct": res.interpretation.water_coverage_pct,
            "class_counts": res.interpretation.class_counts,
            "summary": res.interpretation.summary,
            "annotated_image_b64": img_b64,
            "detections": [d.to_flat_dict() for d in res.interpretation.detections],
        },
        "damage": {
            "damage_level": res.damage.damage_level.value,
            "damage_score": res.damage.damage_score,
            "indicators": res.damage.indicators,
            "explanation": res.damage.explanation,
            "confidence": res.damage.confidence,
            "confidence_limitations": res.damage.confidence_limitations,
        },
        "geospatial": {
            "has_coordinates": res.geospatial.has_coordinates,
            "latitude": res.geospatial.latitude,
            "longitude": res.geospatial.longitude,
            "coordinate_source": res.geospatial.coordinate_source,
            "accessibility": res.geospatial.accessibility.value,
            "road_status_notes": res.geospatial.road_status_notes,
            "weather_summary": res.geospatial.weather_summary,
            "weather_alert": res.geospatial.weather_alert,
            "rainfall_24h_mm": res.geospatial.rainfall_24h_mm,
            "route_distance_km": res.geospatial.route_distance_km,
            "route_duration_min": res.geospatial.route_duration_min,
            "route_coords": res.geospatial.route_coords,
            "route_source": res.geospatial.route_source,
            "nearest_facilities": [
                {
                    "name": f.name,
                    "facility_type": f.facility_type,
                    "latitude": f.latitude,
                    "longitude": f.longitude,
                    "distance_km": f.distance_km,
                }
                for f in res.geospatial.nearest_facilities
            ],
        },
        "risk": {
            "priority": res.risk.priority.value,
            "priority_score": res.risk.priority_score,
            "exposure_count": res.risk.exposure_count,
            "rationale": res.risk.rationale,
            "factors": res.risk.factors,
        },
        "response": {
            "recommended_teams": res.response.recommended_teams,
            "recommended_equipment": res.response.recommended_equipment,
            "recommended_supplies": res.response.recommended_supplies,
            "action_plan": res.response.action_plan,
            "route_guidance": res.response.route_guidance,
            "decision_support_disclaimer": res.response.decision_support_disclaimer,
        },
        "traces": [
            {
                "agent_name": t.agent_name,
                "status": t.status,
                "duration_ms": t.duration_ms,
                "message": t.message,
            }
            for t in res.traces
        ],
    }


@app.get("/")
def serve_frontend() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    return {
        "app": "RESQ-AI EOC",
        "version": "2.0.0",
        "mock_mode": _CONFIG.mock_mode,
        "cv_backend": _ORCHESTRATOR.vision_service.active_backend,
        "facilities_source": _ORCHESTRATOR.geo_service.facilities_source,
        "facilities_count": len(_ORCHESTRATOR.geo_service.facilities_gdf),
        "apis": {
            "opencv_hsv": True,
            "yolov8n": _ORCHESTRATOR.vision_service.active_backend == "yolov8n",
            "open_meteo_weather": True,
            "osm_overpass_facilities": True,
            "osrm_routing": True,
            "nominatim_geocoding": True,
            "gdacs_disaster_feed": True,
            "gemini_multimodal": _CONFIG.gemini_api_key_configured,
        },
        "assessed_count": len(_LATEST_RESULTS),
    }


@app.post("/api/config/keys")
def configure_api_keys(
    gemini_api_key: str = Form(""),
    google_maps_api_key: str = Form(""),
) -> dict[str, Any]:
    """Allow runtime configuration of optional Gemini / Google Maps API keys in memory."""
    import os

    if gemini_api_key.strip():
        os.environ["GEMINI_API_KEY"] = gemini_api_key.strip()
        _ORCHESTRATOR.gemini_service._api_key = gemini_api_key.strip()
        _ORCHESTRATOR.gemini_service._auth_blocked_reason = None
    if google_maps_api_key.strip():
        os.environ["GOOGLE_MAPS_API_KEY"] = google_maps_api_key.strip()
        _ORCHESTRATOR.geo_service._maps_api_key = google_maps_api_key.strip()

    return {
        "gemini_configured": _ORCHESTRATOR.gemini_service.is_live_ready,
        "google_maps_configured": bool(_ORCHESTRATOR.geo_service._maps_api_key),
    }


@app.get("/api/weather")
def get_weather(lat: float = 13.0827, lon: float = 80.2707) -> dict[str, Any]:
    w = _ORCHESTRATOR.weather_service.get_weather(lat, lon)
    return {
        "latitude": w.latitude,
        "longitude": w.longitude,
        "temperature_c": w.temperature_c,
        "current_precip_mm": w.current_precip_mm,
        "next_24h_precip_mm": w.next_24h_precip_mm,
        "max_precip_prob_pct": w.max_precip_prob_pct,
        "wind_speed_kmh": w.wind_speed_kmh,
        "rainfall_alert": w.rainfall_alert,
        "source": w.source,
        "is_live": w.is_live,
    }


@app.get("/api/alerts")
def get_disaster_alerts() -> dict[str, Any]:
    return _FEED_SVC.get_india_flood_alerts(limit=5)


@app.get("/api/geocode")
def geocode_address(q: str) -> dict[str, Any]:
    lat, lon, display = _ORCHESTRATOR.geo_service.geocode_place(q)
    return {"query": q, "latitude": lat, "longitude": lon, "display_name": display}


@app.get("/api/results")
def get_current_results() -> dict[str, Any]:
    return {"count": len(_LATEST_RESULTS), "results": [_serialize_result(r) for r in _LATEST_RESULTS]}


@app.post("/api/assess/floodnet")
def assess_floodnet_bundle(disaster_type: str = "flood") -> dict[str, Any]:
    global _LATEST_RESULTS
    dt = DisasterType(disaster_type) if disaster_type in {d.value for d in DisasterType} else DisasterType.FLOOD
    if dt.value in _FLOODNET_CACHE:
        cached_objs, cached_payload = _FLOODNET_CACHE[dt.value]
        _LATEST_RESULTS = cached_objs
        return cached_payload
    items = _DATASET_SVC.load_real_floodnet_bundle()
    _LATEST_RESULTS = _ORCHESTRATOR.process_batch(items, disaster_type=dt)
    payload = {"count": len(_LATEST_RESULTS), "results": [_serialize_result(r) for r in _LATEST_RESULTS]}
    _FLOODNET_CACHE[dt.value] = (_LATEST_RESULTS, payload)
    return payload


@app.post("/api/assess/demo")
def assess_demo_bundle(disaster_type: str = "flood") -> dict[str, Any]:
    global _LATEST_RESULTS
    dt = DisasterType(disaster_type) if disaster_type in {d.value for d in DisasterType} else DisasterType.FLOOD
    items = _DATASET_SVC.load_demo_bundle()
    _LATEST_RESULTS = _ORCHESTRATOR.process_batch(items, disaster_type=dt)
    return {"count": len(_LATEST_RESULTS), "results": [_serialize_result(r) for r in _LATEST_RESULTS]}


@app.post("/api/assess/video")
def assess_sample_video() -> dict[str, Any]:
    global _LATEST_RESULTS
    vid_path = BASE_DIR / "datasets" / "sample_uav_flood_clip.mp4"
    if not vid_path.exists():
        raise HTTPException(status_code=404, detail="Sample UAV video not found.")
    vid_item = MediaInput(
        item_id="VID-SAMPLE-001",
        filename=vid_path.name,
        media_type="video",
        source_tag="floodnet_video_sample",
        latitude=12.9752,
        longitude=80.2215,
        location_label="Velachery Flood UAV Recon Clip",
        video_path=str(vid_path),
    )
    _LATEST_RESULTS = _ORCHESTRATOR.process_batch([vid_item], disaster_type=DisasterType.FLOOD)
    return {"count": len(_LATEST_RESULTS), "results": [_serialize_result(r) for r in _LATEST_RESULTS]}


@app.post("/api/assess/upload")
async def assess_uploaded_files(
    files: list[UploadFile] = File(...),
    location_label: str = Form("Field Upload Zone"),
    latitude: str = Form(""),
    longitude: str = Form(""),
    disaster_type: str = Form("flood"),
) -> dict[str, Any]:
    global _LATEST_RESULTS
    v_lat, v_lon = validate_coordinates(latitude or None, longitude or None)
    new_inputs: list[MediaInput] = []
    errors: list[str] = []

    for idx, uf in enumerate(files, start=1):
        clean_name = sanitize_filename(uf.filename or f"upload_{idx}")
        ext_ok, media_type = validate_file_extension(clean_name)
        raw_bytes = await uf.read()
        size_ok, size_msg = validate_file_size(len(raw_bytes), _CONFIG.max_upload_mb)

        if not ext_ok or not size_ok:
            errors.append(f"{clean_name}: {size_msg if not size_ok else 'Unsupported file type'}")
            continue

        if media_type == "image":
            new_inputs.append(
                MediaInput(
                    item_id=f"UPL-IMG-{idx:03d}",
                    filename=clean_name,
                    media_type="image",
                    source_tag="uploaded",
                    latitude=v_lat,
                    longitude=v_lon,
                    location_label=location_label.strip() or clean_name,
                    image_bytes=raw_bytes,
                )
            )
        elif media_type == "video":
            suffix = Path(clean_name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name
            new_inputs.append(
                MediaInput(
                    item_id=f"UPL-VID-{idx:03d}",
                    filename=clean_name,
                    media_type="video",
                    source_tag="uploaded",
                    latitude=v_lat,
                    longitude=v_lon,
                    location_label=location_label.strip() or clean_name,
                    video_path=tmp_path,
                )
            )
        elif media_type == "csv":
            try:
                import io

                df = pd.read_csv(io.BytesIO(raw_bytes))
                ok, msg = validate_csv_dataframe(df)
                if not ok:
                    errors.append(f"{clean_name}: {msg}")
                    continue
                new_inputs.extend(_DATASET_SVC.csv_dataframe_to_media_inputs(df, clean_name, "uploaded"))
            except Exception as exc:
                errors.append(f"{clean_name}: {exc}")

    if not new_inputs:
        raise HTTPException(status_code=400, detail={"errors": errors or ["No valid files uploaded."]})

    dt = DisasterType(disaster_type) if disaster_type in {d.value for d in DisasterType} else DisasterType.FLOOD
    try:
        _LATEST_RESULTS = _ORCHESTRATOR.process_batch(new_inputs, disaster_type=dt)
    finally:
        for item in new_inputs:
            if item.video_path:
                Path(item.video_path).unlink(missing_ok=True)
    return {
        "count": len(_LATEST_RESULTS),
        "warnings": errors,
        "results": [_serialize_result(r) for r in _LATEST_RESULTS],
    }


@app.post("/api/gnss/evaluate")
async def evaluate_gnss(
    file: UploadFile | None = File(None),
    use_sample: bool = Form(True),
    gt_lat: float = Form(12.9752),
    gt_lon: float = Form(80.2215),
) -> dict[str, Any]:
    points = []
    if file is not None:
        raw = (await file.read()).decode("utf-8", errors="ignore")
        if (file.filename or "").lower().endswith(".gpx"):
            points = _GNSS_SVC.parse_gpx(raw, is_hardware_verified=False)
        else:
            points = _GNSS_SVC.parse_nmea(raw, is_hardware_verified=False)
    elif use_sample:
        sample_path = BASE_DIR / "datasets" / "sample_navic_uav_track.nmea"
        if sample_path.exists():
            points = _GNSS_SVC.parse_nmea(sample_path.read_text(encoding="utf-8"), is_hardware_verified=False)

    if not points:
        return {"points": [], "accuracy": {"evaluated_count": 0, "note": "No valid GNSS fixes parsed."}}

    acc = evaluate_positional_accuracy(
        [(points[0].latitude, points[0].longitude)],
        [(gt_lat, gt_lon)],
        target_error_m=10.0,
    )
    return {
        "points": [
            {
                "latitude": p.latitude,
                "longitude": p.longitude,
                "altitude_m": p.altitude_m,
                "timestamp": p.timestamp,
                "constellation": p.constellation,
                "hdop": p.hdop,
                "is_hardware_verified": p.is_hardware_verified,
            }
            for p in points
        ],
        "accuracy": acc,
    }


@app.get("/api/export/csv")
def download_csv() -> Response:
    if not _LATEST_RESULTS:
        raise HTTPException(status_code=400, detail="No assessment results to export.")
    data = export_detections_csv(_LATEST_RESULTS)
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="resq_ai_detections.csv"'},
    )


@app.get("/api/export/geojson")
def download_geojson() -> Response:
    if not _LATEST_RESULTS:
        raise HTTPException(status_code=400, detail="No assessment results to export.")
    data, _, _ = export_results_geojson(_LATEST_RESULTS)
    return Response(
        content=data,
        media_type="application/geo+json",
        headers={"Content-Disposition": 'attachment; filename="resq_ai_assessments.geojson"'},
    )


@app.get("/api/export/report")
def download_report() -> Response:
    if not _LATEST_RESULTS:
        raise HTTPException(status_code=400, detail="No assessment results to export.")
    md = generate_markdown_report(_LATEST_RESULTS)
    return Response(
        content=md.encode("utf-8"),
        media_type="text/markdown",
        headers={"Content-Disposition": 'attachment; filename="resq_ai_disaster_report.md"'},
    )

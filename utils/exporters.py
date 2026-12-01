"""Export utilities for CSV, GeoJSON, and Disaster Assessment Reports."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from models.schemas import AssessmentPipelineResult


def results_to_detections_dataframe(results: list[AssessmentPipelineResult]) -> pd.DataFrame:
    """Flatten all detection records across assessed items into a Pandas DataFrame."""
    rows: list[dict[str, Any]] = []
    for res in results:
        for det in res.interpretation.detections:
            flat = det.to_flat_dict()
            flat["location_label"] = res.media.location_label
            flat["damage_level"] = res.damage.damage_level.value
            flat["priority"] = res.risk.priority.value
            flat["accessibility"] = res.geospatial.accessibility.value
            flat["assessed_at"] = res.assessed_at
            rows.append(flat)
    return pd.DataFrame(rows)


def results_to_zone_summary_dataframe(results: list[AssessmentPipelineResult]) -> pd.DataFrame:
    """Create one-row-per-assessed-item summary DataFrame."""
    rows: list[dict[str, Any]] = []
    for res in results:
        rows.append(
            {
                "item_id": res.media.item_id,
                "filename": res.media.filename,
                "media_type": res.media.media_type,
                "source_tag": res.media.source_tag,
                "location_label": res.media.location_label,
                "latitude": res.geospatial.latitude,
                "longitude": res.geospatial.longitude,
                "coordinate_source": res.geospatial.coordinate_source,
                "water_coverage_pct": res.interpretation.water_coverage_pct,
                "people_detected": res.interpretation.class_counts.get("person", 0),
                "vehicles_detected": res.interpretation.class_counts.get("vehicle", 0),
                "buildings_detected": res.interpretation.class_counts.get("building", 0),
                "damage_level": res.damage.damage_level.value,
                "damage_score": res.damage.damage_score,
                "accessibility": res.geospatial.accessibility.value,
                "priority": res.risk.priority.value,
                "priority_score": res.risk.priority_score,
                "is_simulated": res.is_simulated,
                "assessed_at": res.assessed_at,
            }
        )
    return pd.DataFrame(rows)


def export_detections_csv(results: list[AssessmentPipelineResult]) -> bytes:
    """Serialize detection records to UTF-8 CSV bytes."""
    df = results_to_detections_dataframe(results)
    if df.empty:
        df = results_to_zone_summary_dataframe(results)
    return df.to_csv(index=False).encode("utf-8")


def export_results_geojson(results: list[AssessmentPipelineResult]) -> tuple[bytes, int, int]:
    """Export geolocated assessment records to GeoJSON using GeoPandas & Shapely.

    Records without valid coordinates are excluded rather than fabricated.
    Returns (geojson_bytes, exported_count, skipped_no_gps_count).
    """
    geolocated_rows: list[dict[str, Any]] = []
    geometries: list[Point] = []
    skipped = 0

    for res in results:
        lat = res.geospatial.latitude
        lon = res.geospatial.longitude
        if lat is None or lon is None:
            skipped += 1
            continue
        geometries.append(Point(lon, lat))
        geolocated_rows.append(
            {
                "item_id": res.media.item_id,
                "filename": res.media.filename,
                "location_label": res.media.location_label,
                "disaster_type": res.disaster_type,
                "damage_level": res.damage.damage_level.value,
                "damage_score": res.damage.damage_score,
                "priority": res.risk.priority.value,
                "priority_score": res.risk.priority_score,
                "accessibility": res.geospatial.accessibility.value,
                "water_coverage_pct": res.interpretation.water_coverage_pct,
                "people_detected": res.interpretation.class_counts.get("person", 0),
                "vehicles_detected": res.interpretation.class_counts.get("vehicle", 0),
                "buildings_detected": res.interpretation.class_counts.get("building", 0),
                "is_simulated": res.is_simulated,
                "assessed_at": res.assessed_at,
            }
        )

    if not geolocated_rows:
        empty_fc = {
            "type": "FeatureCollection",
            "metadata": {
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "note": "No records had valid GPS coordinates; coordinates are never fabricated.",
                "skipped_without_gps": skipped,
            },
            "features": [],
        }
        return json.dumps(empty_fc, indent=2).encode("utf-8"), 0, skipped

    gdf = gpd.GeoDataFrame(geolocated_rows, geometry=geometries, crs="EPSG:4326")
    geojson_str = gdf.to_json(indent=2)
    return geojson_str.encode("utf-8"), len(geolocated_rows), skipped


def generate_markdown_report(results: list[AssessmentPipelineResult]) -> str:
    """Generate a structured Disaster Assessment & Emergency Response Report in Markdown."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    total = len(results)
    high = sum(1 for r in results if r.risk.priority.value == "High")
    med = sum(1 for r in results if r.risk.priority.value == "Medium")
    low = sum(1 for r in results if r.risk.priority.value == "Low")
    total_people = sum(r.interpretation.class_counts.get("person", 0) for r in results)
    total_vehicles = sum(r.interpretation.class_counts.get("vehicle", 0) for r in results)
    total_buildings = sum(r.interpretation.class_counts.get("building", 0) for r in results)
    any_sim = any(r.is_simulated for r in results)

    lines = [
        "# RESQ-AI Disaster Assessment & Emergency Response Report",
        "",
        f"- **Generated:** {now_str}",
        f"- **Primary Focus:** Flood Disaster Response",
        f"- **Execution Mode:** {'MOCK / SIMULATED MODE (Decision Support Demo)' if any_sim else 'LIVE AI MODE'}",
        f"- **Total Assessed Zones / Items:** {total}",
        "",
        "> **IMPORTANT DISCLAIMER:** All recommendations in this report are **AI-generated decision support** "
        "and may reflect simulated mock outputs. They are **NOT verified emergency instructions**. "
        "Always confirm with field commanders and official emergency services.",
        "",
        "## Executive Summary",
        "",
        f"| Metric | Value |",
        f"|---|---|",
        f"| High Priority Zones | {high} |",
        f"| Medium Priority Zones | {med} |",
        f"| Low Priority Zones | {low} |",
        f"| Visible People Detected | {total_people} |",
        f"| Visible Vehicles Detected | {total_vehicles} |",
        f"| Visible Buildings Detected | {total_buildings} |",
        "",
        "## Zone-by-Zone Assessment",
        "",
    ]

    for idx, res in enumerate(results, start=1):
        coords = (
            f"{res.geospatial.latitude:.5f}, {res.geospatial.longitude:.5f} ({res.geospatial.coordinate_source})"
            if res.geospatial.has_coordinates
            else "Not available (coordinates not invented)"
        )
        lines.extend(
            [
                f"### {idx}. {res.media.location_label} (`{res.media.filename}`)",
                f"- **Priority:** {res.risk.priority.value} (Score: {res.risk.priority_score:.1f}/100)",
                f"- **Damage Level:** {res.damage.damage_level.value} (Score: {res.damage.damage_score:.1f}/100)",
                f"- **Estimated Flood Coverage:** {res.interpretation.water_coverage_pct:.1f}%",
                f"- **Coordinates:** {coords}",
                f"- **Accessibility:** {res.geospatial.accessibility.value}",
                f"- **Exposure:** {res.interpretation.class_counts.get('person', 0)} people, "
                f"{res.interpretation.class_counts.get('vehicle', 0)} vehicles, "
                f"{res.interpretation.class_counts.get('building', 0)} buildings",
                f"- **Damage Indicators:** {', '.join(res.damage.indicators)}",
                f"- **Risk Rationale:** {res.risk.rationale}",
                f"- **Recommended Teams:** {', '.join(res.response.recommended_teams)}",
                f"- **Recommended Equipment:** {', '.join(res.response.recommended_equipment)}",
                f"- **Route Guidance:** {res.response.route_guidance}",
                f"- **Confidence Limitations:** {res.damage.confidence_limitations}",
                "",
            ]
        )

    return "\n".join(lines)

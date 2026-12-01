"""Agent 3: Geospatial Reasoning Agent.

Reads available GPS/EXIF or CSV coordinates (never inventing missing coordinates),
computes nearest Chennai OSM emergency facilities, fetches Open-Meteo rainfall context,
and computes OSRM road routes.
"""

from __future__ import annotations

from agents.base_agent import BaseAgent, PipelineContext
from models.schemas import AccessibilityStatus, GeospatialReasoningOutput
from services.geo_service import GeoService
from services.weather_service import WeatherService
from utils.validators import validate_coordinates


class GeospatialReasoningAgent(BaseAgent):
    name = "Geospatial Reasoning Agent"
    responsibility = "Validate GPS metadata, fetch rainfall & OSM facilities, and compute route accessibility."

    def __init__(self, geo_service: GeoService, weather_service: WeatherService | None = None) -> None:
        self.geo = geo_service
        self.weather = weather_service or WeatherService()

    def run(self, context: PipelineContext) -> None:
        media = context.media
        damage = context.damage
        interp = context.interpretation
        if damage is None or interp is None:
            raise ValueError("Interpretation and Damage outputs required before GeospatialReasoningAgent.")

        lat, lon = validate_coordinates(media.latitude, media.longitude)
        coord_source = "Provided metadata / CSV" if (lat is not None and lon is not None) else ""

        if (lat is None or lon is None) and media.image_bytes:
            exif_lat, exif_lon, exif_src = self.geo.extract_exif_gps(media.image_bytes)
            if exif_lat is not None and exif_lon is not None:
                lat, lon = exif_lat, exif_lon
                coord_source = exif_src

        has_coords = lat is not None and lon is not None
        if not has_coords:
            coord_source = "Unavailable (not invented)"

        media.latitude = lat
        media.longitude = lon

        facilities = self.geo.find_nearest_facilities(lat, lon, limit=3) if has_coords else []

        weather_summary = "Unavailable (No GPS)"
        weather_alert = "Unavailable"
        rainfall_24h = 0.0
        route_dist_km = None
        route_dur_min = None
        route_coords: list[tuple[float, float]] = []
        route_source = "None"

        if has_coords and lat is not None and lon is not None:
            w_ctx = self.weather.get_weather(lat, lon)
            rainfall_24h = w_ctx.next_24h_precip_mm
            weather_alert = w_ctx.rainfall_alert
            weather_summary = (
                f"{w_ctx.rainfall_alert} | Current: {w_ctx.current_precip_mm} mm/h, "
                f"24h Forecast: {w_ctx.next_24h_precip_mm} mm, Wind: {w_ctx.wind_speed_kmh} km/h "
                f"({w_ctx.source})"
            )
            if facilities:
                nearest = facilities[0]
                route_info = self.geo.get_osrm_route(lat, lon, nearest.latitude, nearest.longitude)
                route_dist_km = route_info.get("distance_km")
                route_dur_min = route_info.get("duration_min")
                route_coords = route_info.get("coords", [])
                route_source = str(route_info.get("source", "Haversine"))

        road_blocked_flag = bool(media.metadata.get("road_blocked", False))
        water_pct = interp.water_coverage_pct

        if not has_coords:
            accessibility = AccessibilityStatus.UNKNOWN
            road_notes = (
                "No GPS coordinates available; road accessibility cannot be mapped. "
                "Upload geotagged imagery or a CSV with latitude/longitude."
            )
        elif road_blocked_flag or water_pct >= 70.0:
            accessibility = AccessibilityStatus.INACCESSIBLE
            road_notes = (
                f"Primary road corridors likely submerged/blocked ({water_pct:.1f}% floodwater). "
                "Standard wheeled vehicles cannot pass; boat or aerial access advised."
            )
        elif water_pct >= 40.0 or rainfall_24h >= 35.0:
            accessibility = AccessibilityStatus.PARTIALLY_BLOCKED
            road_notes = (
                f"Partial inundation ({water_pct:.1f}% coverage, 24h rain {rainfall_24h} mm). "
                "High-clearance 4x4 vehicles may traverse cautiously."
            )
        else:
            accessibility = AccessibilityStatus.ACCESSIBLE
            road_notes = (
                f"Low surface water ({water_pct:.1f}% coverage). Standard emergency vehicles "
                "likely able to reach staging perimeter."
            )

        context.geospatial = GeospatialReasoningOutput(
            item_id=media.item_id,
            has_coordinates=has_coords,
            latitude=lat,
            longitude=lon,
            coordinate_source=coord_source,
            accessibility=accessibility,
            nearest_facilities=facilities,
            road_status_notes=road_notes,
            is_simulated=(not has_coords),
            weather_summary=weather_summary,
            weather_alert=weather_alert,
            rainfall_24h_mm=rainfall_24h,
            route_distance_km=route_dist_km,
            route_duration_min=route_dur_min,
            route_coords=route_coords,
            route_source=route_source,
        )

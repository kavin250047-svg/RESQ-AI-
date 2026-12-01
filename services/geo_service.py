"""Geospatial analysis, real Chennai OSM facilities, OSRM routing, and Nominatim geocoding."""

from __future__ import annotations

import io
import math
import time
from typing import Any

import geopandas as gpd
import requests
from PIL import ExifTags, Image
from shapely.geometry import Point

from config.settings import BASE_DIR, AppConfig, get_secret
from models.schemas import NearbyFacility
from utils.logger import get_logger
from utils.sample_data import SAMPLE_FACILITIES
from utils.validators import validate_coordinates

logger = get_logger("resq_ai.services.geo")

FACILITIES_GEOJSON = BASE_DIR / "datasets" / "chennai_emergency_facilities.geojson"
OSRM_ROUTE_URL = "https://router.project-osrm.org/route/v1/driving"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OSM_HEADERS = {"User-Agent": "RESQ-AI-Emergency-Platform/1.0"}


def _dms_to_decimal(dms: tuple[float, float, float], ref: str) -> float:
    degrees, minutes, seconds = [float(x) for x in dms]
    decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if ref in ("S", "W"):
        decimal = -decimal
    return decimal


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 points."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return round(2.0 * r * math.asin(math.sqrt(a)), 2)


class GeoService:
    """Processes GPS metadata, 746 Chennai OSM facilities, OSRM routing, and Nominatim geocoding."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._maps_api_key = get_secret("GOOGLE_MAPS_API_KEY")
        self._facilities_gdf, self.facilities_source = self._load_facilities_gdf()
        self._facilities_proj = self._facilities_gdf.to_crs("EPSG:3857")
        self._route_cache: dict[tuple[float, float, float, float], dict[str, Any]] = {}
        self._last_osm_call = 0.0

    @property
    def facilities_gdf(self) -> gpd.GeoDataFrame:
        return self._facilities_gdf

    @staticmethod
    def _load_facilities_gdf() -> tuple[gpd.GeoDataFrame, str]:
        if FACILITIES_GEOJSON.exists():
            try:
                gdf = gpd.read_file(FACILITIES_GEOJSON)
                if not gdf.empty:
                    if "type" not in gdf.columns and "facility_type" in gdf.columns:
                        gdf["type"] = gdf["facility_type"]
                    logger.info("Loaded %d real Chennai OSM facilities.", len(gdf))
                    return gdf, f"OpenStreetMap Chennai ({len(gdf)} facilities)"
            except Exception as exc:
                logger.warning("Failed loading OSM facilities GeoJSON (%s); using fallback.", exc)

        geoms = [Point(f["longitude"], f["latitude"]) for f in SAMPLE_FACILITIES]
        return gpd.GeoDataFrame(SAMPLE_FACILITIES, geometry=geoms, crs="EPSG:4326"), "Built-in Sample (5)"

    def extract_exif_gps(self, image_bytes: bytes | None) -> tuple[float | None, float | None, str]:
        """Extract GPS latitude/longitude from image EXIF metadata if present."""
        if not image_bytes:
            return None, None, "No image bytes"
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                exif = img.getexif()
                if not exif:
                    return None, None, "No EXIF metadata"
                gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
                if not gps_ifd:
                    return None, None, "No EXIF GPS tags"
                gps_data = {
                    ExifTags.GPSTAGS.get(tag, tag): val for tag, val in gps_ifd.items()
                }
                if (
                    "GPSLatitude" in gps_data
                    and "GPSLatitudeRef" in gps_data
                    and "GPSLongitude" in gps_data
                    and "GPSLongitudeRef" in gps_data
                ):
                    lat = _dms_to_decimal(gps_data["GPSLatitude"], gps_data["GPSLatitudeRef"])
                    lon = _dms_to_decimal(gps_data["GPSLongitude"], gps_data["GPSLongitudeRef"])
                    v_lat, v_lon = validate_coordinates(lat, lon)
                    if v_lat is not None and v_lon is not None:
                        return v_lat, v_lon, "Image EXIF GPS"
        except Exception as exc:
            logger.debug("EXIF GPS extraction skipped: %s", exc)
        return None, None, "No valid EXIF GPS"

    def find_nearest_facilities(
        self,
        latitude: float,
        longitude: float,
        limit: int = 3,
    ) -> list[NearbyFacility]:
        """Compute nearest emergency facilities using cached EPSG:3857 projection & Haversine distance."""
        target_series = gpd.GeoSeries([Point(longitude, latitude)], crs="EPSG:4326").to_crs("EPSG:3857")
        gdf = self._facilities_gdf.copy()
        gdf["planar_dist"] = self._facilities_proj.geometry.distance(target_series.iloc[0])
        nearest = gdf.sort_values("planar_dist").head(limit)

        results: list[NearbyFacility] = []
        for _, row in nearest.iterrows():
            dist_km = haversine_km(
                latitude,
                longitude,
                float(row["latitude"]),
                float(row["longitude"]),
            )
            results.append(
                NearbyFacility(
                    name=str(row["name"]),
                    facility_type=str(row.get("facility_type") or row.get("type", "Facility")),
                    latitude=float(row["latitude"]),
                    longitude=float(row["longitude"]),
                    distance_km=dist_km,
                )
            )
        return results

    def get_osrm_route(
        self,
        start_lat: float,
        start_lon: float,
        end_lat: float,
        end_lon: float,
    ) -> dict[str, Any]:
        """Query OSRM public routing API with rate limiting and Haversine fallback."""
        key = (round(start_lat, 4), round(start_lon, 4), round(end_lat, 4), round(end_lon, 4))
        if key in self._route_cache:
            return self._route_cache[key]

        # Respect OSRM public server policy while keeping UI responsive
        elapsed = time.time() - self._last_osm_call
        if elapsed < 0.35:
            time.sleep(0.35 - elapsed)

        try:
            url = f"{OSRM_ROUTE_URL}/{start_lon},{start_lat};{end_lon},{end_lat}"
            params = {"overview": "full", "geometries": "geojson"}
            self._last_osm_call = time.time()
            resp = requests.get(url, params=params, headers=OSM_HEADERS, timeout=3)
            resp.raise_for_status()
            payload = resp.json()
            routes = payload.get("routes", [])
            if routes:
                r0 = routes[0]
                coords_lonlat = r0["geometry"]["coordinates"]
                route_latlon = [(float(c[1]), float(c[0])) for c in coords_lonlat]
                result = {
                    "distance_km": round(float(r0["distance"]) / 1000.0, 2),
                    "duration_min": round(float(r0["duration"]) / 60.0, 1),
                    "coords": route_latlon,
                    "source": "OSRM OpenStreetMap Routing",
                }
                self._route_cache[key] = result
                return result
        except Exception as exc:
            logger.debug("OSRM routing fallback to Haversine: %s", exc)

        dist = haversine_km(start_lat, start_lon, end_lat, end_lon)
        return {
            "distance_km": dist,
            "duration_min": None,
            "coords": [(start_lat, start_lon), (end_lat, end_lon)],
            "source": "Haversine Direct Fallback",
        }

    def geocode_place(self, query: str) -> tuple[float | None, float | None, str]:
        """Geocode a place name via Nominatim (1 req/sec policy)."""
        if not query.strip():
            return None, None, "Empty query"
        elapsed = time.time() - self._last_osm_call
        if elapsed < 1.1:
            time.sleep(1.1 - elapsed)
        try:
            self._last_osm_call = time.time()
            resp = requests.get(
                NOMINATIM_URL,
                params={"q": query, "format": "json", "limit": 1},
                headers=OSM_HEADERS,
                timeout=8,
            )
            resp.raise_for_status()
            hits = resp.json()
            if hits:
                v_lat, v_lon = validate_coordinates(hits[0].get("lat"), hits[0].get("lon"))
                if v_lat is not None and v_lon is not None:
                    return v_lat, v_lon, str(hits[0].get("display_name", "Nominatim OSM"))
        except Exception as exc:
            logger.warning("Nominatim geocoding failed: %s", exc)
        return None, None, "Geocoding unavailable"

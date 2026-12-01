"""Live & cached rainfall/weather service powered by Open-Meteo API (no key required)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from config.settings import BASE_DIR
from utils.logger import get_logger

logger = get_logger("resq_ai.services.weather")

SNAPSHOT_PATH = BASE_DIR / "datasets" / "chennai_weather_snapshot.json"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"


@dataclass
class WeatherContext:
    """Structured weather & rainfall context for a geographic coordinate."""

    latitude: float
    longitude: float
    current_precip_mm: float
    current_rain_mm: float
    wind_speed_kmh: float
    temperature_c: float
    next_24h_precip_mm: float
    max_precip_prob_pct: float
    rainfall_alert: str
    source: str
    is_live: bool


class WeatherService:
    """Fetches real-time & forecast rainfall from Open-Meteo with local snapshot fallback."""

    def __init__(self) -> None:
        self._cache: dict[tuple[float, float], WeatherContext] = {}

    def get_weather(self, latitude: float, longitude: float) -> WeatherContext:
        """Fetch weather for (lat, lon), caching by rounded coordinate."""
        key = (round(latitude, 2), round(longitude, 2))
        if key in self._cache:
            return self._cache[key]

        try:
            params = {
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,precipitation,rain,showers,wind_speed_10m",
                "hourly": "precipitation,rain,precipitation_probability",
                "daily": "precipitation_sum,precipitation_probability_max",
                "forecast_days": 2,
                "timezone": "Asia/Kolkata",
            }
            resp = requests.get(
                OPEN_METEO_URL,
                params=params,
                headers={"User-Agent": "RESQ-AI/1.0"},
                timeout=3,
            )
            resp.raise_for_status()
            ctx = self._parse_open_meteo_json(
                resp.json(), latitude, longitude, source="Open-Meteo Live API", is_live=True
            )
            self._cache[key] = ctx
            return ctx
        except Exception as exc:
            logger.warning("Open-Meteo live fetch failed (%s); checking local snapshot.", exc)
            return self._load_snapshot_fallback(latitude, longitude)

    def _load_snapshot_fallback(self, latitude: float, longitude: float) -> WeatherContext:
        if SNAPSHOT_PATH.exists():
            try:
                data = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
                return self._parse_open_meteo_json(
                    data,
                    latitude,
                    longitude,
                    source="Cached Chennai Open-Meteo Snapshot",
                    is_live=False,
                )
            except Exception as exc:
                logger.warning("Failed reading weather snapshot: %s", exc)

        return WeatherContext(
            latitude=latitude,
            longitude=longitude,
            current_precip_mm=0.0,
            current_rain_mm=0.0,
            wind_speed_kmh=0.0,
            temperature_c=0.0,
            next_24h_precip_mm=0.0,
            max_precip_prob_pct=0.0,
            rainfall_alert="Unavailable",
            source="Weather data unavailable",
            is_live=False,
        )

    @staticmethod
    def _parse_open_meteo_json(
        data: dict[str, Any],
        latitude: float,
        longitude: float,
        source: str,
        is_live: bool,
    ) -> WeatherContext:
        current = data.get("current", {})
        hourly = data.get("hourly", {})
        daily = data.get("daily", {})

        cur_precip = float(current.get("precipitation") or 0.0)
        cur_rain = float(current.get("rain") or 0.0)
        wind = float(current.get("wind_speed_10m") or 0.0)
        temp = float(current.get("temperature_2m") or 0.0)

        hourly_precip = [float(x or 0.0) for x in hourly.get("precipitation", [])[:24]]
        next_24h = round(sum(hourly_precip), 2)
        probs = [float(x or 0.0) for x in daily.get("precipitation_probability_max", [])]
        max_prob = max(probs) if probs else 0.0

        if cur_precip >= 7.5 or next_24h >= 50.0:
            alert = "Heavy Rainfall / Flash Flood Risk"
        elif cur_precip >= 2.0 or next_24h >= 15.0:
            alert = "Moderate Rainfall"
        else:
            alert = "Light / No Active Rain"

        return WeatherContext(
            latitude=latitude,
            longitude=longitude,
            current_precip_mm=round(cur_precip, 2),
            current_rain_mm=round(cur_rain, 2),
            wind_speed_kmh=round(wind, 1),
            temperature_c=round(temp, 1),
            next_24h_precip_mm=next_24h,
            max_precip_prob_pct=round(max_prob, 1),
            rainfall_alert=alert,
            source=source,
            is_live=is_live,
        )

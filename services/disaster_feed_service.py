"""Live Disaster Alerts Feed powered by GDACS (Global Disaster Alert and Coordination System)."""

from __future__ import annotations

from typing import Any

import requests

from utils.logger import get_logger

logger = get_logger("resq_ai.services.disaster_feed")

GDACS_API_URL = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH"


class DisasterFeedService:
    """Fetches open-access India flood alerts from GDACS with graceful offline fallback."""

    def get_india_flood_alerts(self, limit: int = 5) -> dict[str, Any]:
        try:
            resp = requests.get(
                GDACS_API_URL,
                params={"eventlist": "FL", "country": "IND"},
                headers={"User-Agent": "RESQ-AI-Emergency-Platform/1.0"},
                timeout=8,
            )
            resp.raise_for_status()
            data = resp.json()
            features = data.get("features", [])[:limit]
            alerts = []
            for feat in features:
                props = feat.get("properties", {})
                geom = feat.get("geometry", {})
                coords = geom.get("coordinates", [])
                alerts.append(
                    {
                        "event_id": props.get("eventid"),
                        "name": props.get("name") or props.get("htmldescription") or "India Flood Event",
                        "alert_level": props.get("alertlevel", "Green"),
                        "severity": props.get("severitydata", {}).get("severitytext", ""),
                        "from_date": props.get("fromdate", ""),
                        "to_date": props.get("todate", ""),
                        "url": props.get("url", {}).get("report", ""),
                        "longitude": coords[0] if len(coords) >= 2 else None,
                        "latitude": coords[1] if len(coords) >= 2 else None,
                    }
                )
            return {
                "source": "GDACS Official UN/EC Feed",
                "is_live": True,
                "count": len(alerts),
                "alerts": alerts,
            }
        except Exception as exc:
            logger.debug("GDACS feed unavailable (%s)", exc)
            return {
                "source": "GDACS Feed Unavailable (Offline / Timeout)",
                "is_live": False,
                "count": 0,
                "alerts": [],
            }

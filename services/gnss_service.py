"""NavIC-compatible GNSS positioning, NMEA 0183 / GPX parsing, and accuracy evaluation."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from utils.validators import validate_coordinates


@dataclass
class GNSSPoint:
    """Single NavIC/GPS/Multi-GNSS positioning fix."""

    latitude: float
    longitude: float
    altitude_m: float | None
    timestamp: str
    constellation: str
    hdop: float | None = None
    fix_quality: int | None = None
    is_hardware_verified: bool = False


def _nmea_coord_to_decimal(raw: str, hemi: str) -> float | None:
    if not raw or not hemi:
        return None
    try:
        val = float(raw)
        degrees = int(val // 100)
        minutes = val - (degrees * 100)
        dec = degrees + (minutes / 60.0)
        if hemi in ("S", "W"):
            dec = -dec
        return round(dec, 6)
    except ValueError:
        return None


def _talker_to_constellation(talker: str) -> str:
    return {
        "GI": "NavIC (IRNSS)",
        "IR": "NavIC (IRNSS)",
        "GP": "GPS",
        "GL": "GLONASS",
        "GA": "Galileo",
        "GN": "Multi-GNSS (NavIC/GPS)",
    }.get(talker.upper(), f"GNSS ({talker})")


def geodesic_error_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute horizontal positional error in meters between measured fix and ground truth."""
    r_m = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return round(2.0 * r_m * math.asin(math.sqrt(a)), 2)


def evaluate_positional_accuracy(
    measured_points: list[tuple[float, float]],
    ground_truth_points: list[tuple[float, float]],
    target_error_m: float = 10.0,
) -> dict[str, object]:
    """Evaluate mean positional error (m) against a ground-truth reference set."""
    if not measured_points or len(measured_points) != len(ground_truth_points):
        return {
            "evaluated_count": 0,
            "mean_error_m": None,
            "max_error_m": None,
            "meets_10m_target": None,
            "note": "Matching ground-truth reference points required to measure positional error.",
        }

    errors = [
        geodesic_error_meters(m[0], m[1], g[0], g[1])
        for m, g in zip(measured_points, ground_truth_points)
    ]
    mean_err = round(sum(errors) / len(errors), 2)
    max_err = round(max(errors), 2)
    return {
        "evaluated_count": len(errors),
        "mean_error_m": mean_err,
        "max_error_m": max_err,
        "target_m": target_error_m,
        "meets_10m_target": mean_err <= target_error_m,
        "errors_m": errors,
    }


class GNSSService:
    """Parses NMEA 0183 (including NavIC GI/GN talkers) and GPX tracks."""

    def parse_nmea(self, nmea_text: str, is_hardware_verified: bool = False) -> list[GNSSPoint]:
        points: list[GNSSPoint] = []
        for raw_line in nmea_text.splitlines():
            line = raw_line.strip()
            if not line.startswith("$") or len(line) < 7:
                continue
            body = line.split("*")[0]
            parts = body.split(",")
            sentence_id = parts[0][1:]
            talker = sentence_id[:2]
            msg_type = sentence_id[2:]

            if msg_type == "GGA" and len(parts) >= 10:
                lat = _nmea_coord_to_decimal(parts[2], parts[3])
                lon = _nmea_coord_to_decimal(parts[4], parts[5])
                v_lat, v_lon = validate_coordinates(lat, lon)
                if v_lat is None or v_lon is None:
                    continue
                fix_q = int(parts[6]) if parts[6].isdigit() else None
                hdop = float(parts[8]) if parts[8] else None
                alt = float(parts[9]) if parts[9] else None
                points.append(
                    GNSSPoint(
                        latitude=v_lat,
                        longitude=v_lon,
                        altitude_m=alt,
                        timestamp=parts[1] or "Unknown",
                        constellation=_talker_to_constellation(talker),
                        hdop=hdop,
                        fix_quality=fix_q,
                        is_hardware_verified=is_hardware_verified,
                    )
                )
            elif msg_type == "RMC" and len(parts) >= 7 and parts[2] == "A":
                lat = _nmea_coord_to_decimal(parts[3], parts[4])
                lon = _nmea_coord_to_decimal(parts[5], parts[6])
                v_lat, v_lon = validate_coordinates(lat, lon)
                if v_lat is None or v_lon is None:
                    continue
                date_str = parts[9] if len(parts) > 9 else ""
                ts = f"{date_str} {parts[1]}".strip()
                points.append(
                    GNSSPoint(
                        latitude=v_lat,
                        longitude=v_lon,
                        altitude_m=None,
                        timestamp=ts or "Unknown",
                        constellation=_talker_to_constellation(talker),
                        is_hardware_verified=is_hardware_verified,
                    )
                )
        return points

    def parse_gpx(self, gpx_text: str, is_hardware_verified: bool = False) -> list[GNSSPoint]:
        points: list[GNSSPoint] = []
        root = ET.fromstring(gpx_text)
        for elem in root.iter():
            if elem.tag.endswith(("trkpt", "wpt")):
                v_lat, v_lon = validate_coordinates(elem.attrib.get("lat"), elem.attrib.get("lon"))
                if v_lat is None or v_lon is None:
                    continue
                alt = None
                ts = "Unknown"
                for child in elem:
                    if child.tag.endswith("ele") and child.text:
                        alt = float(child.text)
                    elif child.tag.endswith("time") and child.text:
                        ts = child.text.strip()
                points.append(
                    GNSSPoint(
                        latitude=v_lat,
                        longitude=v_lon,
                        altitude_m=alt,
                        timestamp=ts,
                        constellation="GPX Track (GNSS)",
                        is_hardware_verified=is_hardware_verified,
                    )
                )
        return points

"""Input validation and sanitization helpers for RESQ-AI."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
ALLOWED_CSV_EXTENSIONS = {".csv"}


def sanitize_filename(filename: str) -> str:
    """Strip path traversal characters and normalize filename."""
    base = Path(filename).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base) or "unnamed_file"


def validate_file_extension(filename: str) -> tuple[bool, str]:
    """Return (is_valid, media_type) for supported image, video, or CSV files."""
    ext = Path(filename).suffix.lower()
    if ext in ALLOWED_IMAGE_EXTENSIONS:
        return True, "image"
    if ext in ALLOWED_VIDEO_EXTENSIONS:
        return True, "video"
    if ext in ALLOWED_CSV_EXTENSIONS:
        return True, "csv"
    return False, "unsupported"


def validate_file_size(size_bytes: int, max_mb: int = 100) -> tuple[bool, str]:
    """Validate uploaded file size against configured maximum."""
    if size_bytes <= 0:
        return False, "Uploaded file is empty (0 bytes)."
    max_bytes = max_mb * 1024 * 1024
    if size_bytes > max_bytes:
        return False, f"File exceeds maximum allowed size of {max_mb} MB."
    return True, "OK"


def validate_coordinates(lat: object, lon: object) -> tuple[float | None, float | None]:
    """Validate latitude/longitude pairs; return (None, None) if invalid or missing.

    Never invents or defaults coordinates.
    """
    if lat is None or lon is None:
        return None, None
    try:
        if pd.isna(lat) or pd.isna(lon):
            return None, None
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return None, None

    if -90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0:
        # Reject exact (0.0, 0.0) null-island sentinel unless explicitly valid; treat as missing
        if lat_f == 0.0 and lon_f == 0.0:
            return None, None
        return round(lat_f, 6), round(lon_f, 6)
    return None, None


def validate_csv_dataframe(df: pd.DataFrame) -> tuple[bool, str]:
    """Ensure uploaded CSV has at least one row and recognizable columns."""
    if df.empty:
        return False, "CSV file contains no data rows."
    normalized = {str(c).strip().lower() for c in df.columns}
    has_geo = ("latitude" in normalized and "longitude" in normalized) or (
        "lat" in normalized and "lon" in normalized
    )
    has_location = any(k in normalized for k in ("location", "area", "zone", "site_name", "name"))
    if not (has_geo or has_location):
        return (
            False,
            "CSV must include ('latitude', 'longitude') or ('lat', 'lon') or a location/zone column.",
        )
    return True, "OK"

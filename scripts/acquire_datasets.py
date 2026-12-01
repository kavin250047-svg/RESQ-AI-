"""Autonomous dataset acquisition & validation script for RESQ-AI.

Downloads open-access, permissively licensed datasets for:
1. Chennai Emergency Facilities (OpenStreetMap Overpass API)
2. Chennai Rainfall & Weather Snapshot (Open-Meteo API)
3. FloodNet UAV Flood Imagery Samples (CDLA-Permissive-1.0 via HuggingFace)
4. Ultralytics YOLOv8n pretrained weights (AGPL-3.0 / Ultralytics)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import geopandas as gpd
import requests
from shapely.geometry import Point

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
FLOODNET_DIR = DATASETS_DIR / "floodnet_samples"
MODELS_DIR = BASE_DIR / "models_weights"

HEADERS = {"User-Agent": "RESQ-AI-Hackathon-Platform/1.0 (https://github.com/resq-ai)"}


def acquire_chennai_facilities() -> None:
    print("[1/4] Querying OpenStreetMap Overpass API for Chennai emergency facilities...")
    overpass_endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ]
    # Bounding box covering Greater Chennai Metropolitan Area (lat 12.85..13.20, lon 80.05..80.33)
    query = """
    [out:json][timeout:45];
    (
      node["amenity"="hospital"](12.85,80.05,13.20,80.33);
      node["amenity"="fire_station"](12.85,80.05,13.20,80.33);
      node["emergency"="shelter"](12.85,80.05,13.20,80.33);
      node["amenity"="social_facility"]["social_facility"="shelter"](12.85,80.05,13.20,80.33);
    );
    out body;
    """
    data = None
    for ep in overpass_endpoints:
        try:
            resp = requests.post(ep, data={"data": query}, headers=HEADERS, timeout=45)
            resp.raise_for_status()
            data = resp.json()
            print(f"    Connected to Overpass mirror: {ep}")
            break
        except Exception as exc:
            print(f"    Mirror {ep} failed ({exc}), trying next...")
    if data is None:
        raise RuntimeError("All Overpass API mirrors failed.")

    rows = []
    geoms = []
    seen_coords = set()
    for el in data.get("elements", []):
        lat = el.get("lat")
        lon = el.get("lon")
        tags = el.get("tags", {})
        name = tags.get("name") or tags.get("name:en")
        if not lat or not lon or not name:
            continue
        key = (round(float(lat), 5), round(float(lon), 5), name)
        if key in seen_coords:
            continue
        seen_coords.add(key)

        amenity = tags.get("amenity", "")
        emergency = tags.get("emergency", "")
        if amenity == "hospital":
            ftype = "Hospital"
        elif amenity == "fire_station":
            ftype = "Fire & Rescue"
        elif emergency == "shelter" or tags.get("social_facility") == "shelter":
            ftype = "Relief Shelter"
        else:
            ftype = "Emergency Facility"

        rows.append(
            {
                "osm_id": el.get("id"),
                "name": name,
                "facility_type": ftype,
                "latitude": round(float(lat), 6),
                "longitude": round(float(lon), 6),
                "source": "OpenStreetMap Overpass API",
            }
        )
        geoms.append(Point(float(lon), float(lat)))

    gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")
    out_path = DATASETS_DIR / "chennai_emergency_facilities.geojson"
    gdf.to_file(out_path, driver="GeoJSON")
    print(f"    Saved {len(gdf)} deduplicated Chennai facilities to {out_path}")


def acquire_chennai_weather() -> None:
    print("[2/4] Fetching Chennai live & 7-day rainfall data from Open-Meteo API...")
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": 13.0827,
        "longitude": 80.2707,
        "current": "temperature_2m,precipitation,rain,showers,wind_speed_10m",
        "hourly": "precipitation,rain,precipitation_probability",
        "daily": "precipitation_sum,precipitation_probability_max",
        "past_days": 3,
        "forecast_days": 3,
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    out_path = DATASETS_DIR / "chennai_weather_snapshot.json"
    out_path.write_text(json.dumps(resp.json(), indent=2), encoding="utf-8")
    print(f"    Saved Open-Meteo Chennai weather snapshot to {out_path}")


def acquire_floodnet_samples() -> None:
    print("[3/4] Downloading FloodNet UAV sample images (CDLA-Permissive-1.0)...")
    FLOODNET_DIR.mkdir(parents=True, exist_ok=True)
    # Query HuggingFace repo file listing for takara-ai/FloodNet_2021-Track_2_Dataset_HF
    tree_url = "https://huggingface.co/api/datasets/takara-ai/FloodNet_2021-Track_2_Dataset_HF/tree/main/train_image/img"
    resp = requests.get(tree_url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    files = [f["path"] for f in resp.json() if f.get("path", "").lower().endswith((".jpg", ".jpeg", ".png"))]

    downloaded = 0
    seen_hashes = set()
    for rel_path in files[:8]:
        if downloaded >= 4:
            break
        raw_url = f"https://huggingface.co/datasets/takara-ai/FloodNet_2021-Track_2_Dataset_HF/resolve/main/{rel_path}"
        img_resp = requests.get(raw_url, headers=HEADERS, timeout=45)
        if img_resp.status_code != 200:
            continue
        digest = hashlib.sha256(img_resp.content).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)

        fname = Path(rel_path).name
        dest = FLOODNET_DIR / f"floodnet_{fname}"
        dest.write_bytes(img_resp.content)

        # Validate readability with OpenCV
        img = cv2.imread(str(dest))
        if img is None or img.size == 0:
            dest.unlink(missing_ok=True)
            continue
        h, w = img.shape[:2]
        print(f"    Validated {dest.name} ({w}x{h})")
        downloaded += 1


def acquire_yolo_weights() -> None:
    print("[4/4] Verifying Ultralytics YOLOv8n weights...")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO

    model = YOLO(str(MODELS_DIR / "yolov8n.pt"))
    print(f"    YOLOv8n ready with {len(model.names)} COCO classes.")


def main() -> None:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    acquire_chennai_facilities()
    acquire_chennai_weather()
    acquire_floodnet_samples()
    acquire_yolo_weights()
    print("Dataset & model acquisition complete.")


if __name__ == "__main__":
    main()

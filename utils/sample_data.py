"""Synthetic demonstration dataset generator for RESQ-AI Mock Mode.

Generates realistic UAV/satellite-style flood imagery using OpenCV/NumPy and
sample telemetry CSV records with real Chennai/Tamil Nadu flood-prone coordinates
for immediate hackathon demonstration without external datasets or API keys.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from models.schemas import MediaInput

# Sample emergency facilities in Chennai region (used for local Shapely proximity analysis)
SAMPLE_FACILITIES: list[dict[str, object]] = [
    {
        "name": "Rajiv Gandhi Government General Hospital",
        "type": "Hospital",
        "latitude": 13.0815,
        "longitude": 80.2757,
    },
    {
        "name": "Velachery Relief & Evacuation Shelter",
        "type": "Relief Shelter",
        "latitude": 12.9785,
        "longitude": 80.2209,
    },
    {
        "name": "Tambaram Fire & Rescue Station",
        "type": "Fire & Rescue",
        "latitude": 12.9249,
        "longitude": 80.1000,
    },
    {
        "name": "Adyar NDRF Forward Staging Base",
        "type": "NDRF Base",
        "latitude": 13.0012,
        "longitude": 80.2565,
    },
    {
        "name": "Mudichur Community Emergency Hub",
        "type": "Relief Shelter",
        "latitude": 12.9125,
        "longitude": 80.0714,
    },
]


def _render_synthetic_flood_scene(
    width: int = 800,
    height: int = 520,
    water_ratio: float = 0.65,
    seed: int = 42,
    scene_title: str = "UAV FLOOD RECON",
) -> bytes:
    """Create a deterministic synthetic aerial flood image encoded as PNG bytes."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Dry urban terrain base (slate/olive-gray)
    img[:, :] = (65, 78, 72)

    # Floodwater polygon covering bottom/left or organic region based on water_ratio
    water_height = int(height * min(max(water_ratio, 0.15), 0.92))
    pts = np.array(
        [
            [0, height],
            [0, height - water_height],
            [int(width * 0.35), max(20, height - water_height - 30)],
            [int(width * 0.72), max(40, height - int(water_height * 0.85))],
            [width, max(30, height - int(water_height * 0.92))],
            [width, height],
        ],
        dtype=np.int32,
    )
    # Muddy floodwater tone (BGR)
    cv2.fillPoly(img, [pts], (128, 102, 58))

    # Subtle water ripples
    for _ in range(18):
        rx = int(rng.integers(40, width - 80))
        ry = int(rng.integers(max(40, height - water_height), height - 20))
        rw = int(rng.integers(30, 90))
        cv2.ellipse(img, (rx, ry), (rw, 4), 0, 0, 180, (150, 128, 86), 1)

    # Roadway (partially submerged)
    cv2.line(img, (0, int(height * 0.55)), (width, int(height * 0.42)), (52, 56, 62), 28)
    cv2.line(img, (0, int(height * 0.55)), (width, int(height * 0.42)), (190, 190, 140), 1)

    # Rooftops / Buildings
    buildings = [
        (90, 80, 195, 165, (140, 135, 130)),
        (260, 110, 380, 200, (165, 148, 128)),
        (480, 75, 620, 175, (130, 125, 135)),
        (140, 290, 250, 385, (155, 130, 115)),
        (540, 285, 670, 395, (145, 138, 132)),
    ]
    for x1, y1, x2, y2, color in buildings:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (45, 45, 50), 2)

    # Vehicles (stranded / parked)
    vehicles = [(310, 240, 348, 262), (430, 215, 470, 237), (610, 195, 646, 217)]
    for x1, y1, x2, y2 in vehicles:
        cv2.rectangle(img, (x1, y1), (x2, y2), (210, 220, 230), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 40), 1)

    # People clusters on rooftops / elevated road
    people_pts = [(145, 125), (160, 132), (320, 155), (585, 330), (602, 338), (205, 335)]
    for px, py in people_pts:
        cv2.circle(img, (px, py), 5, (60, 190, 255), -1)
        cv2.circle(img, (px, py), 6, (20, 20, 20), 1)

    # Subtle telemetry stamp
    cv2.rectangle(img, (12, 12), (360, 42), (15, 25, 42), -1)
    cv2.putText(
        img,
        f"DEMO UAV | {scene_title}",
        (20, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (56, 189, 248),
        1,
        cv2.LINE_AA,
    )

    ok, encoded = cv2.imencode(".png", img)
    return encoded.tobytes() if ok else b""


def build_demo_media_inputs() -> list[MediaInput]:
    """Return 3 realistic flood-scenario demonstration inputs with real Chennai-area coordinates."""
    specs = [
        {
            "item_id": "DEMO-001",
            "filename": "uav_velachery_flood_sector_a.png",
            "location_label": "Velachery Sector A (Low-Lying Residential)",
            "latitude": 12.9752,
            "longitude": 80.2215,
            "water_ratio": 0.78,
            "seed": 101,
            "title": "VELACHERY SECTOR A",
        },
        {
            "item_id": "DEMO-002",
            "filename": "uav_mudichur_bridge_approach.png",
            "location_label": "Mudichur Outer Ring Approach",
            "latitude": 12.9148,
            "longitude": 80.0751,
            "water_ratio": 0.62,
            "seed": 202,
            "title": "MUDICHUR BRIDGE",
        },
        {
            "item_id": "DEMO-003",
            "filename": "sat_adyar_estuary_east.png",
            "location_label": "Adyar Estuary East Corridor",
            "latitude": 13.0067,
            "longitude": 80.2543,
            "water_ratio": 0.36,
            "seed": 303,
            "title": "ADYAR CORRIDOR",
        },
    ]

    items: list[MediaInput] = []
    for spec in specs:
        img_bytes = _render_synthetic_flood_scene(
            water_ratio=float(spec["water_ratio"]),
            seed=int(spec["seed"]),
            scene_title=str(spec["title"]),
        )
        items.append(
            MediaInput(
                item_id=str(spec["item_id"]),
                filename=str(spec["filename"]),
                media_type="image",
                source_tag="demo_sample",
                latitude=float(spec["latitude"]),
                longitude=float(spec["longitude"]),
                location_label=str(spec["location_label"]),
                image_bytes=img_bytes,
                metadata={"demo_water_ratio": spec["water_ratio"], "sensor": "Synthetic UAV RGB"},
            )
        )
    return items


def build_demo_csv_dataframe() -> pd.DataFrame:
    """Return a sample CSV DataFrame for demonstration CSV ingestion."""
    return pd.DataFrame(
        [
            {
                "zone_id": "CSV-101",
                "location": "Pallikaranai Marsh North",
                "latitude": 12.9464,
                "longitude": 80.2072,
                "reported_water_depth_m": 1.6,
                "stranded_people_estimate": 18,
                "road_blocked": True,
            },
            {
                "zone_id": "CSV-102",
                "location": "Tambaram West Bus Depot",
                "latitude": 12.9271,
                "longitude": 80.1128,
                "reported_water_depth_m": 0.9,
                "stranded_people_estimate": 7,
                "road_blocked": False,
            },
            {
                "zone_id": "CSV-103",
                "location": "Unmapped Field Report (No GPS)",
                "latitude": None,
                "longitude": None,
                "reported_water_depth_m": 1.2,
                "stranded_people_estimate": 5,
                "road_blocked": True,
            },
        ]
    )

"""External disaster dataset, FloodNet UAV imagery, and CSV ingestion service."""

from __future__ import annotations

import pandas as pd

from config.settings import BASE_DIR
from models.schemas import MediaInput
from utils.sample_data import build_demo_csv_dataframe, build_demo_media_inputs
from utils.validators import sanitize_filename, validate_coordinates

FLOODNET_DIR = BASE_DIR / "datasets" / "floodnet_samples"

# Real Chennai flood-prone coordinates paired with downloaded FloodNet UAV scenes for demo
CHENNAI_DEMO_ZONES = [
    ("Velachery Sector A (Chennai Geo + FloodNet UAV)", 12.9752, 80.2215),
    ("Mudichur Bridge Approach (Chennai Geo + FloodNet UAV)", 12.9148, 80.0751),
    ("Pallikaranai Marsh North (Chennai Geo + FloodNet UAV)", 12.9464, 80.2072),
    ("Adyar Estuary Corridor (Chennai Geo + FloodNet UAV)", 13.0067, 80.2543),
]


class DatasetService:
    """Loads real FloodNet + Chennai datasets, synthetic demos, and uploaded CSVs."""

    def load_real_floodnet_bundle(self) -> list[MediaInput]:
        """Load downloaded FloodNet UAV images paired with Chennai OSM/weather telemetry."""
        items: list[MediaInput] = []
        if FLOODNET_DIR.exists():
            imgs = sorted(FLOODNET_DIR.glob("*.JPG"))
            for idx, img_path in enumerate(imgs):
                label, lat, lon = CHENNAI_DEMO_ZONES[idx % len(CHENNAI_DEMO_ZONES)]
                items.append(
                    MediaInput(
                        item_id=f"FN-{idx + 1:03d}",
                        filename=img_path.name,
                        media_type="image",
                        source_tag="floodnet_open_dataset",
                        latitude=lat,
                        longitude=lon,
                        altitude_m=65.0,
                        constellation="Multi-GNSS (NavIC/GPS Demo Pin)",
                        location_label=label,
                        image_bytes=img_path.read_bytes(),
                        metadata={
                            "dataset": "FloodNet (CDLA-Permissive-1.0)",
                            "geo_note": "UAV image from FloodNet; mapped to Chennai flood-prone zone for local OSM/Open-Meteo demo.",
                        },
                    )
                )

        if not items:
            # Fallback on cloud deployments where FloodNet JPGs aren't stored in Git
            items.extend(build_demo_media_inputs())

        demo_df = build_demo_csv_dataframe()
        items.extend(self.csv_dataframe_to_media_inputs(demo_df, "chennai_flood_telemetry.csv", "chennai_demo_csv"))
        return items

    def load_demo_bundle(self) -> list[MediaInput]:
        """Return synthetic UAV/satellite images and CSV records (lightweight fallback)."""
        items = build_demo_media_inputs()
        demo_df = build_demo_csv_dataframe()
        items.extend(self.csv_dataframe_to_media_inputs(demo_df, "demo_flood_telemetry.csv", "demo_sample"))
        return items

    def csv_dataframe_to_media_inputs(
        self,
        df: pd.DataFrame,
        filename: str,
        source_tag: str = "uploaded",
    ) -> list[MediaInput]:
        """Convert validated CSV rows into standardized MediaInput objects."""
        clean_name = sanitize_filename(filename)
        cols = {str(c).strip().lower(): c for c in df.columns}
        lat_col = cols.get("latitude") or cols.get("lat")
        lon_col = cols.get("longitude") or cols.get("lon")
        alt_col = cols.get("altitude_m") or cols.get("altitude") or cols.get("ele")
        loc_col = (
            cols.get("location")
            or cols.get("area")
            or cols.get("zone")
            or cols.get("site_name")
            or cols.get("name")
        )
        id_col = cols.get("zone_id") or cols.get("id")

        items: list[MediaInput] = []
        for idx, row in df.iterrows():
            raw_lat = row[lat_col] if lat_col else None
            raw_lon = row[lon_col] if lon_col else None
            lat, lon = validate_coordinates(raw_lat, raw_lon)
            alt = float(row[alt_col]) if alt_col and pd.notna(row[alt_col]) else None
            loc_label = (
                str(row[loc_col]).strip()
                if loc_col and pd.notna(row[loc_col])
                else f"CSV Row {idx + 1}"
            )
            item_id = (
                str(row[id_col]).strip()
                if id_col and pd.notna(row[id_col])
                else f"CSV-{idx + 1:03d}"
            )
            meta = {str(k): (None if pd.isna(v) else v) for k, v in row.items()}
            items.append(
                MediaInput(
                    item_id=item_id,
                    filename=clean_name,
                    media_type="csv_record",
                    source_tag=source_tag,
                    latitude=lat,
                    longitude=lon,
                    altitude_m=alt,
                    location_label=loc_label,
                    metadata=meta,
                )
            )
        return items

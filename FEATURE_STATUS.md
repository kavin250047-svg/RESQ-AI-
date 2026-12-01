# RESQ-AI — Dataset & API Inventory and Feature Status

## 1. Acquired Datasets (Verified & Stored in `datasets/` & `models_weights/`)
| Resource | Source & License | Local Path | Verified Contents |
|---|---|---|---|
| **Chennai Emergency Facilities** | OpenStreetMap Overpass API (`ODbL`) | `datasets/chennai_emergency_facilities.geojson` | **746** deduplicated facilities (`738` Hospitals, `5` Relief Shelters, `3` Fire & Rescue) |
| **FloodNet UAV Flood Imagery** | HuggingFace `takara-ai/FloodNet_2021-Track_2_Dataset_HF` (`CDLA-Permissive-1.0`) | `datasets/floodnet_samples/` | **4** validated `4000×3000` UAV flood images (`floodnet_10165.JPG`, `10166.JPG`, `10168.JPG`, `10170.JPG`) |
| **Chennai Rainfall Snapshot** | Open-Meteo API (`CC BY 4.0`, no key) | `datasets/chennai_weather_snapshot.json` | Live + 6-day hourly/daily precipitation & wind snapshot for Chennai (`13.0827, 80.2707`) |
| **Sample NavIC/Multi-GNSS Track** | Local synthetic NMEA 0183 sample | `datasets/sample_navic_uav_track.nmea` | 4 NMEA sentences (`$GIGGA`, `$GNGGA`, `$GNRMC`) for parser & 10m accuracy testing |
| **Sample UAV Flood Video** | Generated from FloodNet frames | `datasets/sample_uav_flood_clip.mp4` | `703 KB` `.mp4` clip for end-to-end keyframe sampling & YOLOv8n video testing |
| **YOLOv8n Pretrained Weights** | Ultralytics (`AGPL-3.0`) | `models_weights/yolov8n.pt` | `6.2 MB`, 80 COCO classes (`person`, `car`, `truck`, `bus`, `motorcycle`, `boat`) |

## 2. Integrated APIs
- **Open-Meteo Forecast API** (`services/weather_service.py`): Free, no API key required (10,000 req/day). Tested live (`29.1°C`, `Light / No Active Rain`) with automatic offline fallback to `chennai_weather_snapshot.json`.
- **OpenStreetMap Overpass / OSRM / Nominatim** (`services/geo_service.py`): Free, no API key required, rate-limited (`<= 1 req/sec`) with `User-Agent` header and Haversine fallback. Tested live OSRM routing (`0.53 km`, `1.2 min`, 32 polyline points) and live Nominatim geocoding (`Velachery, Chennai` -> `12.977261, 80.220918`).
- **Google Gemini API** (`services/gemini_service.py`): Optional integration via `GEMINI_API_KEY`. Falls back cleanly to deterministic local reasoning when key is not provided.

## 3. Remaining Limitations & Hardware/Model Notes
1. **Building Detection in Real CV Mode**: Standard COCO `yolov8n.pt` detects `person` and `vehicle` classes (`car`, `truck`, `bus`, `motorcycle`, `boat`). Structural `building` candidates in `VisionService` use an OpenCV edge/contour heuristic rather than a dedicated FloodNet-trained segmentation model.
2. **NavIC Hardware Integration**: `services/gnss_service.py` parses real NMEA 0183 (`$GIGGA`/`$GNGGA`/`$GNRMC`) and GPX telemetry and evaluates mean positional error against a 10m target, but **live NavIC reception requires a compatible L5/S-band NavIC GNSS receiver**.
3. **FloodNet Imagery Geography**: The 4 FloodNet UAV images are from Hurricane Harvey (US) under `CDLA-Permissive-1.0` and are paired with Chennai coordinates for end-to-end local OSM/weather/routing demonstration until local Chennai UAV imagery is uploaded.
4. **Gemini Multimodal Reasoning**: Requires user-supplied `GEMINI_API_KEY` in `.env` to invoke live Gemini API calls.

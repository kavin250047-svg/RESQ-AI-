# RESQ-AI
### Agentic AI-Powered Disaster Assessment and Emergency Response System

**Event:** PromptWars AI Hackathon 2026  
**Institution:** Rajalakshmi Institute of Technology  
**Primary Focus:** Flood Disaster Response (Chennai & Tamil Nadu, India) — Extensible Multi-Hazard Architecture

---

## 1. Project Overview

**RESQ-AI** is a modular, multi-agent disaster assessment and emergency response platform designed to turn raw UAV/drone imagery, video clips, field telemetry CSVs, and NavIC-compatible GNSS tracks into prioritized situational intelligence and rescue decision support.

The repository includes:
- **FastAPI + Custom EOC Web Dashboard** (`api/server.py`, `frontend/`): A dark tactical Emergency Operations Centre interface featuring Leaflet (OSM Dark + Esri World Imagery Satellite), Chart.js analytics, multi-file upload, and one-click exports.
- **Streamlit EOC Dashboard** (`app.py`, `ui/`): The modular Streamlit application supporting interactive analysis, Folium mapping, Plotly charts, and downloadable reports.

---

## 2. Problem Statement

During severe urban floods (such as monsoon flooding in Chennai, Tamil Nadu), emergency operations centres face fragmented data: drone footage, citizen reports, weather bulletins, and hospital/shelter maps live in separate silos. First responders need an automated pipeline that can rapidly detect exposed people and vehicles, estimate floodwater extent, map accessible road routes to nearby emergency facilities, prioritize high-risk zones, and generate structured reports without fabricating missing location data.

---

## 3. Key Objectives

- Analyze uploaded disaster images, UAV videos, and CSV telemetry using modular computer vision and OpenCV pipelines.
- Coordinate five specialized AI agents through a central orchestrator (`DisasterOrchestrator`) rather than a single monolithic prompt.
- Integrate real open-access geospatial, weather, routing, and disaster alert APIs (OpenStreetMap, OSRM, Nominatim, Open-Meteo, GDACS).
- Enforce strict geospatial integrity: extract EXIF/CSV/GNSS coordinates when present and **never invent missing coordinates**.
- Support NavIC-compatible NMEA 0183 / GPX positioning workflows and evaluate horizontal accuracy against a 10-meter target when ground truth is provided.
- Export structured outputs as **CSV**, **GeoJSON**, and **Markdown** disaster assessment reports.

---

## 4. Existing Application Features

### Implemented & Verified
- **Multi-Format Input & Validation (`utils/validators.py`)**: Supports multi-file upload for images (`.jpg`, `.png`, `.tif`, `.webp`), videos (`.mp4`, `.avi`, `.mov`), CSV telemetry, and `.nmea`/`.gpx` GNSS tracks with extension, size, coordinate, and filename sanitization checks.
- **Real Computer Vision + OpenCV Segmentation (`services/vision_service.py`)**:
  - **Ultralytics YOLOv8n** (`person` and `vehicle` detection on images and sampled video keyframes).
  - **OpenCV HSV** floodwater coverage estimation.
  - **OpenCV Structural Heuristic** for rooftop/building candidate bounding boxes.
  - Deterministic **Mock CV** fallback mode when `RESQ_MOCK_MODE=true`.
- **Live Weather & Rainfall (`services/weather_service.py`)**: Queries **Open-Meteo** for live temperature, precipitation, 24h rainfall forecast, and wind speed, with offline snapshot fallback.
- **Chennai Geospatial & Routing (`services/geo_service.py`)**: Queries **746** deduplicated Chennai emergency facilities (`738` Hospitals, `5` Relief Shelters, `3` Fire & Rescue stations) from OpenStreetMap, computes **OSRM** driving routes with Haversine fallback, and geocodes addresses via **Nominatim**.
- **Live Disaster Alerts (`services/disaster_feed_service.py`)**: Fetches active India flood alerts from **GDACS** (UN/EC).
- **NavIC-Compatible GNSS Evaluator (`services/gnss_service.py`)**: Parses `$GIGGA`, `$GNGGA`, `$GNRMC`, and GPX tracks and computes geodesic error in meters against reference coordinates.
- **Exports (`utils/exporters.py`)**: Exports detection records to **CSV**, geolocated assessments to **GeoJSON** (omitting unmapped records), and full **Markdown** reports.

### Simulated / Heuristic Components
- **Emergency Response Recommendations**: Rule-based AI decision support clearly labelled as **advisory only — not verified emergency instructions**.
- **Google Gemini Multimodal Reasoning (`services/gemini_service.py`)**: Optional; automatically falls back to local deterministic reasoning when `GEMINI_API_KEY` is absent or lacks billing/quota.

---

## 5. Technology Stack

- **Backend & APIs:** Python 3.14, FastAPI, Uvicorn, Requests, Python-Dotenv
- **Web UIs:** HTML5 / CSS3 / Vanilla JS + Leaflet.js + Chart.js (Primary EOC UI), Streamlit + Folium + Plotly (Streamlit UI)
- **AI & Computer Vision:** Ultralytics YOLOv8n, OpenCV (`opencv-python`), Google GenAI SDK (`google-genai`)
- **Geospatial & Data:** GeoPandas, Shapely, Pandas, NumPy, Pillow (EXIF GPS)
- **Testing:** Python `unittest`, FastAPI `TestClient`, Streamlit `AppTest`

---

## 6. Architecture Overview

RESQ-AI orchestrates **five specialized agents** sequentially via `DisasterOrchestrator` (`agents/orchestrator.py`):

1. **Image Interpretation Agent** (`agents/image_interpretation_agent.py`): Decodes images/video keyframes, estimates floodwater percentage, runs YOLOv8n / Mock CV, and renders annotated previews.
2. **Damage Assessment Agent** (`agents/damage_assessment_agent.py`): Classifies damage (`Critical` → `Minimal`), lists visible indicators, and states confidence limitations.
3. **Geospatial Reasoning Agent** (`agents/geospatial_reasoning_agent.py`): Validates GPS/EXIF coordinates, fetches Open-Meteo rainfall, finds nearest Chennai OSM facilities, computes OSRM road routes, and classifies accessibility.
4. **Risk Prioritisation Agent** (`agents/risk_prioritisation_agent.py`): Scores and assigns `High`, `Medium`, or `Low` rescue priority using damage severity, human/asset exposure, and access isolation.
5. **Emergency Response Planning Agent** (`agents/emergency_response_agent.py`): Generates team, equipment, supply, and route recommendations with mandatory decision-support disclaimers.

---

## 7. Dashboard Screenshot

![RESQ-AI Emergency Operations Centre Dashboard](screenshots/resq_ai_eoc_dashboard.png)

---

## 8. Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/kavin250047-svg/RESQ-AI-.git
   cd RESQ-AI-
   ```
2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Acquire datasets and YOLOv8n weights (optional if using Mock Mode):**
   ```bash
   python scripts/acquire_datasets.py
   ```
   *(Downloads FloodNet UAV sample images and `yolov8n.pt`, and refreshes Chennai OSM facilities and Open-Meteo weather snapshot.)*

---

## 9. How to Run the Applications

### Option A: FastAPI Emergency Operations Centre (Recommended)
```bash
python -m uvicorn api.server:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser.

### Option B: Streamlit Application
```bash
streamlit run app.py
```

### Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

---

## 10. API Configuration Instructions

All core mapping, weather, routing, geocoding, and local CV features run **without API keys**.  
To optionally enable Google Gemini multimodal reasoning:

1. Copy the environment template:
   ```bash
   copy .env.example .env
   ```
2. Add your key in `.env` (never commit `.env` to GitHub):
   ```ini
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```

---

## 11. Dataset Sources and Licences

| Dataset / Resource | Source | Licence | Included in Repo / Fetch Method |
|---|---|---|---|
| **Chennai Emergency Facilities** | OpenStreetMap Overpass API | `ODbL` | Included (`datasets/chennai_emergency_facilities.geojson`, 746 points) |
| **Chennai Weather Snapshot** | Open-Meteo API | `CC BY 4.0` | Included (`datasets/chennai_weather_snapshot.json`) |
| **FloodNet UAV Imagery** | HuggingFace `takara-ai/FloodNet_2021-Track_2_Dataset_HF` | `CDLA-Permissive-1.0` | Fetched via `scripts/acquire_datasets.py` (excluded from Git to keep repo lightweight) |
| **YOLOv8n Weights** | Ultralytics | `AGPL-3.0` | Fetched via `scripts/acquire_datasets.py` (excluded from Git) |
| **Sample NavIC NMEA Track** | Local synthetic NMEA 0183 test file | `MIT / Project` | Included (`datasets/sample_navic_uav_track.nmea`) |

---

## 12. Current Limitations

- **Building Detection:** Standard COCO `yolov8n.pt` detects `person` and `vehicle` classes; building candidates currently rely on an OpenCV edge/contour heuristic rather than a dedicated FloodNet segmentation model.
- **NavIC Hardware:** `services/gnss_service.py` parses NMEA 0183 (`$GIGGA`, `$GNGGA`, `$GNRMC`) and GPX tracks, but live NavIC signal reception requires a compatible L5/S-band hardware receiver.
- **Gemini API Tier:** Live Gemini calls require a billing-enabled or free-tier-eligible Google AI Studio project (`GEMINI_API_KEY`).
- **Prototype Status:** This system is a hackathon prototype for decision support and is **not** certified for autonomous life-safety dispatch.

---

## 13. Future Enhancements

- Fine-tune a dedicated segmentation model (e.g., FloodNet / RescueNet) for pixel-accurate building and road inundation masks.
- Integrate live ISRO Bhuvan / Sentinel-1 SAR flood extent layers for cloud-penetrating satellite monitoring.
- Connect a live NavIC L5/S-band receiver stream over serial/WebSocket for real-time UAV telemetry.
- Add persistent database storage (PostGIS) for multi-incident command history.

"""Automated unit tests for RESQ-AI core modules, agents, geospatial rules, and exporters."""

from __future__ import annotations

import json
import unittest

import pandas as pd

from agents.orchestrator import DisasterOrchestrator
from config.settings import BASE_DIR, AppConfig, DisasterType
from models.schemas import AccessibilityStatus, MediaInput
from services.dataset_service import DatasetService
from services.gnss_service import GNSSService, evaluate_positional_accuracy
from services.geo_service import GeoService
from services.weather_service import WeatherService
from utils.exporters import export_detections_csv, export_results_geojson, generate_markdown_report
from utils.validators import (
    sanitize_filename,
    validate_coordinates,
    validate_csv_dataframe,
    validate_file_extension,
    validate_file_size,
)


class TestValidators(unittest.TestCase):
    def test_sanitize_filename_removes_traversal(self) -> None:
        self.assertEqual(sanitize_filename("../../evil file?.png"), "evil_file_.png")

    def test_validate_file_extension(self) -> None:
        self.assertEqual(validate_file_extension("drone.jpg"), (True, "image"))
        self.assertEqual(validate_file_extension("clip.MP4"), (True, "video"))
        self.assertEqual(validate_file_extension("zones.csv"), (True, "csv"))
        self.assertEqual(validate_file_extension("script.exe"), (False, "unsupported"))

    def test_validate_file_size(self) -> None:
        self.assertFalse(validate_file_size(0, 50)[0])
        self.assertTrue(validate_file_size(1024, 50)[0])
        self.assertFalse(validate_file_size(60 * 1024 * 1024, 50)[0])

    def test_validate_coordinates_never_invents(self) -> None:
        self.assertEqual(validate_coordinates(None, None), (None, None))
        self.assertEqual(validate_coordinates(0.0, 0.0), (None, None))
        self.assertEqual(validate_coordinates(95.0, 80.0), (None, None))
        self.assertEqual(validate_coordinates(12.9752, 80.2215), (12.9752, 80.2215))

    def test_validate_csv_dataframe(self) -> None:
        good_df = pd.DataFrame([{"location": "Velachery", "latitude": 12.97, "longitude": 80.22}])
        bad_df = pd.DataFrame([{"foo": 1, "bar": 2}])
        self.assertTrue(validate_csv_dataframe(good_df)[0])
        self.assertFalse(validate_csv_dataframe(bad_df)[0])


class TestOrchestratorAndExports(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AppConfig(
            mock_mode=True,
            default_disaster=DisasterType.FLOOD,
            log_level="WARNING",
            max_upload_mb=100,
            gemini_api_key_configured=False,
            gemini_model="gemini-2.5-flash",
            google_maps_api_key_configured=False,
            cv_model_backend="mock",
            cv_confidence_threshold=0.45,
            cv_video_frame_sample_rate=30,
        )
        self.orchestrator = DisasterOrchestrator(self.config)
        self.demo_items = DatasetService().load_demo_bundle()

    def test_demo_bundle_pipeline_completes_all_5_agents(self) -> None:
        results = self.orchestrator.process_batch(self.demo_items, DisasterType.FLOOD)
        self.assertEqual(len(results), len(self.demo_items))
        for res in results:
            self.assertEqual(len(res.traces), 5)
            self.assertTrue(all(t.status == "completed" for t in res.traces))
            self.assertTrue(res.is_simulated)
            self.assertIn("NOT verified emergency instructions", res.response.decision_support_disclaimer)

    def test_missing_gps_never_invented(self) -> None:
        results = self.orchestrator.process_batch(self.demo_items, DisasterType.FLOOD)
        unmapped = [r for r in results if r.media.item_id == "CSV-103"]
        self.assertEqual(len(unmapped), 1)
        self.assertFalse(unmapped[0].geospatial.has_coordinates)
        self.assertIsNone(unmapped[0].geospatial.latitude)
        self.assertEqual(unmapped[0].geospatial.accessibility, AccessibilityStatus.UNKNOWN)

    def test_csv_geojson_and_markdown_exports(self) -> None:
        results = self.orchestrator.process_batch(self.demo_items, DisasterType.FLOOD)
        csv_bytes = export_detections_csv(results)
        self.assertIn(b"object_class", csv_bytes)

        geojson_bytes, exported_cnt, skipped_cnt = export_results_geojson(results)
        parsed = json.loads(geojson_bytes.decode("utf-8"))
        self.assertEqual(parsed["type"], "FeatureCollection")
        self.assertEqual(exported_cnt, 5)
        self.assertEqual(skipped_cnt, 1)

        report = generate_markdown_report(results)
        self.assertIn("RESQ-AI Disaster Assessment & Emergency Response Report", report)
        self.assertIn("MOCK / SIMULATED MODE", report)


class TestRealIntegrationsAndGNSS(unittest.TestCase):
    def test_real_chennai_osm_facilities_loaded(self) -> None:
        cfg = AppConfig.from_env()
        geo = GeoService(cfg)
        self.assertGreater(len(geo.facilities_gdf), 100)
        nearest = geo.find_nearest_facilities(12.9752, 80.2215, limit=3)
        self.assertEqual(len(nearest), 3)
        self.assertGreater(nearest[0].distance_km, 0.0)

    def test_real_yolov8n_on_floodnet_sample(self) -> None:
        weights = BASE_DIR / "models_weights" / "yolov8n.pt"
        sample_img = BASE_DIR / "datasets" / "floodnet_samples" / "floodnet_10165.JPG"
        if not (weights.exists() and sample_img.exists()):
            self.skipTest("YOLOv8n weights or FloodNet sample not present")
        cfg = AppConfig.from_env()
        orch = DisasterOrchestrator(cfg)
        self.assertEqual(orch.vision_service.active_backend, "yolov8n")

        items = DatasetService().load_real_floodnet_bundle()[:1]
        res = orch.process_item(items[0], DisasterType.FLOOD)
        self.assertEqual(res.interpretation.cv_backend, "yolov8n")
        self.assertFalse(res.interpretation.is_simulated)
        self.assertIsNotNone(res.interpretation.annotated_image_bytes)

    def test_navic_nmea_parsing_and_10m_accuracy_eval(self) -> None:
        nmea_path = BASE_DIR / "datasets" / "sample_navic_uav_track.nmea"
        self.assertTrue(nmea_path.exists())
        gnss = GNSSService()
        pts = gnss.parse_nmea(nmea_path.read_text(encoding="utf-8"), is_hardware_verified=False)
        self.assertEqual(len(pts), 4)
        self.assertEqual(pts[0].constellation, "NavIC (IRNSS)")
        self.assertAlmostEqual(pts[0].latitude, 12.9752, places=4)
        self.assertAlmostEqual(pts[0].longitude, 80.2215, places=4)

        acc = evaluate_positional_accuracy(
            [(pts[0].latitude, pts[0].longitude)],
            [(12.9752, 80.2215)],
            target_error_m=10.0,
        )
        self.assertTrue(acc["meets_10m_target"])
        self.assertLessEqual(acc["mean_error_m"], 10.0)

    def test_weather_service_snapshot_fallback(self) -> None:
        ws = WeatherService()
        ctx = ws._load_snapshot_fallback(13.0827, 80.2707)
        self.assertIn("Open-Meteo", ctx.source)
        self.assertGreater(ctx.temperature_c, 0.0)

    def test_real_video_keyframe_pipeline(self) -> None:
        vid_path = BASE_DIR / "datasets" / "sample_uav_flood_clip.mp4"
        if not vid_path.exists():
            self.skipTest("Sample UAV video clip not present")
        cfg = AppConfig.from_env()
        orch = DisasterOrchestrator(cfg)
        vid_item = MediaInput(
            item_id="VID-TEST-001",
            filename=vid_path.name,
            media_type="video",
            source_tag="test_video",
            latitude=12.9752,
            longitude=80.2215,
            location_label="Velachery Video Test",
            video_path=str(vid_path),
        )
        res = orch.process_item(vid_item, DisasterType.FLOOD)
        self.assertGreaterEqual(res.interpretation.frames_analysed, 2)
        self.assertIsNotNone(res.interpretation.annotated_image_bytes)


class TestFastAPIEndpoints(unittest.TestCase):
    def test_fastapi_routes_and_security_validation(self) -> None:
        from fastapi.testclient import TestClient
        from api.server import app

        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)

        status = client.get("/api/status")
        self.assertEqual(status.status_code, 200)
        self.assertGreater(status.json()["facilities_count"], 100)

        demo = client.post("/api/assess/demo")
        self.assertEqual(demo.status_code, 200)
        self.assertEqual(demo.json()["count"], 6)

        self.assertEqual(client.get("/api/export/csv").status_code, 200)
        self.assertEqual(client.get("/api/export/geojson").status_code, 200)
        self.assertEqual(client.get("/api/export/report").status_code, 200)

        gnss = client.post("/api/gnss/evaluate")
        self.assertEqual(gnss.status_code, 200)
        self.assertTrue(gnss.json()["accuracy"]["meets_10m_target"])

        bad_upload = client.post(
            "/api/assess/upload",
            files={"files": ("malware.exe", b"MZ...", "application/octet-stream")},
        )
        self.assertEqual(bad_upload.status_code, 400)


if __name__ == "__main__":
    unittest.main()

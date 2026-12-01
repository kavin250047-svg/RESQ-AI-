"""Computer Vision detection and OpenCV image/video processing service.

Supports real Ultralytics YOLOv8n inference (`models_weights/yolov8n.pt`) with
OpenCV HSV floodwater segmentation, plus deterministic Mock CV fallback.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from config.settings import BASE_DIR, AppConfig
from models.schemas import BoundingBox
from utils.logger import get_logger

logger = get_logger("resq_ai.services.vision")

CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (56, 189, 248),       # Sky cyan
    "vehicle": (34, 197, 94),       # Emerald green
    "building": (250, 204, 21),     # Amber yellow
    "flooded_area": (239, 68, 68),  # Alert red
}

YOLO_VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle", "boat"}


class VisionService:
    """Handles OpenCV decoding, video keyframe sampling, water-coverage heuristics, and YOLOv8n/Mock CV."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._yolo_model = None
        self._active_backend = "mock"
        if (not config.mock_mode) and config.cv_model_backend == "yolo":
            weights_path = BASE_DIR / "models_weights" / "yolov8n.pt"
            model_ref = str(weights_path) if weights_path.exists() else "yolov8n.pt"
            try:
                from ultralytics import YOLO

                self._yolo_model = YOLO(model_ref)
                self._active_backend = "yolov8n"
                logger.info("Loaded real YOLOv8n weights from %s", model_ref)
            except Exception as exc:
                logger.warning("Failed to load YOLOv8n (%s); falling back to mock CV.", exc)

    @property
    def active_backend(self) -> str:
        return self._active_backend

    def decode_image(self, image_bytes: bytes) -> np.ndarray | None:
        """Decode raw image bytes into an OpenCV BGR ndarray."""
        if not image_bytes:
            return None
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def estimate_water_coverage_pct(self, bgr_img: np.ndarray) -> float:
        """Estimate visible floodwater/murky-water coverage using HSV + color heuristics."""
        if bgr_img is None or bgr_img.size == 0:
            return 0.0
        # Downscale large 4K UAV images for fast HSV computation
        h, w = bgr_img.shape[:2]
        if w > 960:
            scale = 960.0 / float(w)
            bgr_small = cv2.resize(bgr_img, (960, max(1, int(h * scale))))
        else:
            bgr_small = bgr_img

        hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
        mask_muddy = cv2.inRange(hsv, np.array([10, 20, 40]), np.array([35, 175, 185]))
        mask_blue_water = cv2.inRange(hsv, np.array([85, 30, 35]), np.array([130, 210, 195]))
        combined = cv2.bitwise_or(mask_muddy, mask_blue_water)
        ratio = float(np.count_nonzero(combined)) / float(combined.size)
        return round(min(98.0, max(0.0, ratio * 100.0)), 1)

    def sample_video_keyframes(
        self, video_path: str | Path, max_frames: int = 4
    ) -> list[tuple[int, np.ndarray]]:
        """Extract up to `max_frames` evenly spaced keyframes from a video file."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning("Unable to open video file: %s", video_path)
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            frames: list[tuple[int, np.ndarray]] = []
            idx = 0
            step = max(1, self.config.cv_video_frame_sample_rate)
            while len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % step == 0:
                    frames.append((idx, frame))
                idx += 1
            cap.release()
            return frames

        step = max(1, total_frames // max_frames)
        keyframes: list[tuple[int, np.ndarray]] = []
        for f_idx in range(0, total_frames, step):
            if len(keyframes) >= max_frames:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                keyframes.append((f_idx, frame))
        cap.release()
        return keyframes

    def detect_objects(
        self,
        bgr_img: np.ndarray,
        seed_key: str,
        water_coverage_pct: float,
    ) -> tuple[list[BoundingBox], str]:
        """Run real YOLOv8n inference if active, otherwise deterministic Mock CV.

        Returns (boxes, backend_used).
        """
        if bgr_img is None or bgr_img.size == 0:
            return [], "none"

        if self._yolo_model is not None and self._active_backend == "yolov8n":
            return self._detect_with_yolo(bgr_img, water_coverage_pct), "yolov8n"
        return self._detect_mock(bgr_img, seed_key, water_coverage_pct), "mock"

    def _detect_with_yolo(self, bgr_img: np.ndarray, water_coverage_pct: float) -> list[BoundingBox]:
        h, w = bgr_img.shape[:2]
        boxes: list[BoundingBox] = []
        results = self._yolo_model.predict(
            source=bgr_img,
            conf=self.config.cv_confidence_threshold,
            imgsz=960,
            verbose=False,
        )
        for r in results:
            names = r.names
            for b in r.boxes:
                cls_id = int(b.cls[0].item())
                raw_name = str(names.get(cls_id, "")).lower()
                conf = float(b.conf[0].item())
                if raw_name == "person":
                    mapped = "person"
                elif raw_name in YOLO_VEHICLE_CLASSES:
                    mapped = "vehicle"
                else:
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
                boxes.append(BoundingBox(x1, y1, x2, y2, mapped, conf))

        if water_coverage_pct >= 30.0:
            boxes.append(
                BoundingBox(
                    x1=max(5, int(w * 0.04)),
                    y1=max(5, int(h * (1.0 - min(0.85, water_coverage_pct / 100.0)))),
                    x2=min(w - 5, int(w * 0.96)),
                    y2=h - 5,
                    label="flooded_area",
                    confidence=min(0.96, 0.65 + (water_coverage_pct / 300.0)),
                )
            )

        # Supplement COCO YOLOv8n with OpenCV structural rooftop/building candidates
        boxes.extend(self._detect_building_candidates(bgr_img))
        return boxes

    def _detect_building_candidates(self, bgr_img: np.ndarray, max_boxes: int = 6) -> list[BoundingBox]:
        """Heuristic OpenCV rooftop/structure candidate detector for aerial imagery."""
        h, w = bgr_img.shape[:2]
        scale = 800.0 / float(w) if w > 800 else 1.0
        small = (
            cv2.resize(bgr_img, (800, max(1, int(h * scale))))
            if scale < 1.0
            else bgr_img
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 60, 160)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sh, sw = small.shape[:2]
        min_area = (sh * sw) * 0.006
        max_area = (sh * sw) * 0.18

        candidates: list[BoundingBox] = []
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(cnt)
            if not (min_area <= area <= max_area):
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            rect_area = float(bw * bh)
            if rect_area <= 0:
                continue
            extent = area / rect_area
            aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if extent >= 0.45 and aspect <= 3.5:
                candidates.append(
                    BoundingBox(
                        x1=int(round(x / scale)),
                        y1=int(round(y / scale)),
                        x2=int(round((x + bw) / scale)),
                        y2=int(round((y + bh) / scale)),
                        label="building",
                        confidence=round(min(0.68, 0.46 + extent * 0.22), 2),
                    )
                )
            if len(candidates) >= max_boxes:
                break
        return candidates

    def _detect_mock(
        self, bgr_img: np.ndarray, seed_key: str, water_coverage_pct: float
    ) -> list[BoundingBox]:
        h, w = bgr_img.shape[:2]
        digest = hashlib.sha256(seed_key.encode("utf-8")).hexdigest()
        rng = np.random.default_rng(int(digest[:8], 16))
        boxes: list[BoundingBox] = []
        threshold = self.config.cv_confidence_threshold

        for _ in range(int(rng.integers(2, 5))):
            bw = int(rng.integers(max(40, w // 10), max(60, w // 5)))
            bh = int(rng.integers(max(35, h // 10), max(55, h // 5)))
            x1 = int(rng.integers(10, max(15, w - bw - 10)))
            y1 = int(rng.integers(10, max(15, h - bh - 10)))
            conf = float(rng.uniform(0.72, 0.94))
            if conf >= threshold:
                boxes.append(BoundingBox(x1, y1, x1 + bw, y1 + bh, "building", conf))

        for _ in range(int(rng.integers(1, 4))):
            vw = int(rng.integers(max(24, w // 22), max(40, w // 14)))
            vh = int(rng.integers(max(16, h // 26), max(28, h // 16)))
            x1 = int(rng.integers(10, max(15, w - vw - 10)))
            y1 = int(rng.integers(10, max(15, h - vh - 10)))
            conf = float(rng.uniform(0.60, 0.89))
            if conf >= threshold:
                boxes.append(BoundingBox(x1, y1, x1 + vw, y1 + vh, "vehicle", conf))

        n_people = int(rng.integers(2, 6)) if water_coverage_pct > 25 else int(rng.integers(0, 3))
        for _ in range(n_people):
            pw = max(16, w // 36)
            ph = max(20, h // 24)
            x1 = int(rng.integers(10, max(15, w - pw - 10)))
            y1 = int(rng.integers(10, max(15, h - ph - 10)))
            conf = float(rng.uniform(0.52, 0.86))
            if conf >= threshold:
                boxes.append(BoundingBox(x1, y1, x1 + pw, y1 + ph, "person", conf))

        if water_coverage_pct >= 30.0:
            boxes.append(
                BoundingBox(
                    x1=max(5, int(w * 0.04)),
                    y1=max(5, int(h * (1.0 - min(0.85, water_coverage_pct / 100.0)))),
                    x2=min(w - 5, int(w * 0.96)),
                    y2=h - 5,
                    label="flooded_area",
                    confidence=min(0.96, 0.65 + (water_coverage_pct / 300.0)),
                )
            )

        # Supplement COCO YOLOv8n with OpenCV structural rooftop/building candidates
        boxes.extend(self._detect_building_candidates(bgr_img))
        return boxes

    def _detect_building_candidates(self, bgr_img: np.ndarray, max_boxes: int = 6) -> list[BoundingBox]:
        """Heuristic OpenCV rooftop/structure candidate detector for aerial imagery."""
        h, w = bgr_img.shape[:2]
        scale = 800.0 / float(w) if w > 800 else 1.0
        small = (
            cv2.resize(bgr_img, (800, max(1, int(h * scale))))
            if scale < 1.0
            else bgr_img
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 60, 160)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sh, sw = small.shape[:2]
        min_area = (sh * sw) * 0.006
        max_area = (sh * sw) * 0.18

        candidates: list[BoundingBox] = []
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(cnt)
            if not (min_area <= area <= max_area):
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            rect_area = float(bw * bh)
            if rect_area <= 0:
                continue
            extent = area / rect_area
            aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if extent >= 0.45 and aspect <= 3.5:
                candidates.append(
                    BoundingBox(
                        x1=int(round(x / scale)),
                        y1=int(round(y / scale)),
                        x2=int(round((x + bw) / scale)),
                        y2=int(round((y + bh) / scale)),
                        label="building",
                        confidence=round(min(0.68, 0.46 + extent * 0.22), 2),
                    )
                )
            if len(candidates) >= max_boxes:
                break
        return candidates

    def draw_bounding_boxes(self, bgr_img: np.ndarray, boxes: list[BoundingBox]) -> bytes:
        """Render bounding boxes onto a web-optimized copy (max 1280px wide) and return PNG bytes."""
        h, w = bgr_img.shape[:2]
        scale = 1280.0 / float(w) if w > 1280 else 1.0
        annotated = (
            cv2.resize(bgr_img, (1280, max(1, int(h * scale))))
            if scale < 1.0
            else bgr_img.copy()
        )

        for box in boxes:
            x1 = int(round(box.x1 * scale))
            y1 = int(round(box.y1 * scale))
            x2 = int(round(box.x2 * scale))
            y2 = int(round(box.y2 * scale))
            color = CLASS_COLORS_BGR.get(box.label, (200, 200, 200))
            thickness = 2 if box.label != "flooded_area" else 1
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            if box.label != "flooded_area":
                label_text = f"{box.label} {box.confidence:.2f}"
                ty = max(16, y1 - 6)
                cv2.rectangle(
                    annotated,
                    (x1, ty - 14),
                    (x1 + len(label_text) * 7 + 8, ty + 2),
                    color,
                    -1,
                )
                cv2.putText(
                    annotated,
                    label_text,
                    (x1 + 4, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (10, 15, 25),
                    1,
                    cv2.LINE_AA,
                )
        ok, encoded = cv2.imencode(".png", annotated)
        return encoded.tobytes() if ok else b""

"""Agent 1: Image Interpretation Agent.

Responsible for decoding images or sampling video keyframes, running CV detection
via VisionService, estimating floodwater coverage, and generating annotated previews.
"""

from __future__ import annotations

from collections import Counter

from agents.base_agent import BaseAgent, PipelineContext
from models.schemas import DetectionRecord, ImageInterpretationOutput
from services.vision_service import VisionService


class ImageInterpretationAgent(BaseAgent):
    name = "Image Interpretation Agent"
    responsibility = "Detect people, vehicles, buildings, and flooded zones from imagery/video."

    def __init__(self, vision_service: VisionService) -> None:
        self.vision = vision_service

    def run(self, context: PipelineContext) -> None:
        media = context.media
        is_sim = context.config.mock_mode
        detections: list[DetectionRecord] = []
        class_counts: Counter[str] = Counter()
        annotated_bytes: bytes | None = None
        water_pct = 0.0
        frames_analysed = 0

        backend_used = "none"

        if media.media_type == "image" and media.image_bytes:
            bgr = self.vision.decode_image(media.image_bytes)
            if bgr is not None:
                frames_analysed = 1
                water_pct = self.vision.estimate_water_coverage_pct(bgr)
                boxes, backend_used = self.vision.detect_objects(
                    bgr, f"{media.item_id}:{media.filename}", water_pct
                )
                annotated_bytes = self.vision.draw_bounding_boxes(bgr, boxes)
                is_sim = backend_used != "yolov8n"
                for idx, box in enumerate(boxes, start=1):
                    class_counts[box.label] += 1
                    detections.append(
                        DetectionRecord(
                            detection_id=f"{media.item_id}-DET-{idx:03d}",
                            item_id=media.item_id,
                            filename=media.filename,
                            object_class=box.label,
                            confidence=box.confidence,
                            bbox=box,
                            latitude=media.latitude,
                            longitude=media.longitude,
                            is_simulated=is_sim,
                            frame_index=0,
                        )
                    )

        elif media.media_type == "video" and media.video_path:
            keyframes = self.vision.sample_video_keyframes(media.video_path, max_frames=4)
            frames_analysed = len(keyframes)
            water_samples: list[float] = []
            det_counter = 1
            for f_idx, frame in keyframes:
                f_water = self.vision.estimate_water_coverage_pct(frame)
                water_samples.append(f_water)
                boxes, backend_used = self.vision.detect_objects(
                    frame, f"{media.item_id}:{media.filename}:{f_idx}", f_water
                )
                is_sim = backend_used != "yolov8n"
                if annotated_bytes is None:
                    annotated_bytes = self.vision.draw_bounding_boxes(frame, boxes)
                for box in boxes:
                    class_counts[box.label] += 1
                    detections.append(
                        DetectionRecord(
                            detection_id=f"{media.item_id}-DET-{det_counter:03d}",
                            item_id=media.item_id,
                            filename=media.filename,
                            object_class=box.label,
                            confidence=box.confidence,
                            bbox=box,
                            latitude=media.latitude,
                            longitude=media.longitude,
                            is_simulated=is_sim,
                            frame_index=f_idx,
                        )
                    )
                    det_counter += 1
            if water_samples:
                water_pct = round(sum(water_samples) / len(water_samples), 1)

        elif media.media_type == "csv_record":
            # Derive structured counts from CSV telemetry without fabricating image detections
            people_est = int(media.metadata.get("stranded_people_estimate") or 0)
            depth_m = float(media.metadata.get("reported_water_depth_m") or 0.0)
            water_pct = round(min(95.0, max(5.0, depth_m * 42.0)), 1)
            if people_est > 0:
                class_counts["person"] = people_est
                detections.append(
                    DetectionRecord(
                        detection_id=f"{media.item_id}-CSV-001",
                        item_id=media.item_id,
                        filename=media.filename,
                        object_class="person",
                        confidence=0.80,
                        bbox=None,
                        latitude=media.latitude,
                        longitude=media.longitude,
                        is_simulated=is_sim,
                        frame_index=None,
                    )
                )

        backend_note = (
            "YOLOv8n (real CV for people/vehicles) + OpenCV HSV floodwater segmentation"
            if backend_used == "yolov8n"
            else "Deterministic Mock CV + OpenCV HSV floodwater segmentation"
        )
        summary = (
            f"[{backend_note}] Analysed {frames_analysed} frame(s); estimated flood coverage {water_pct:.1f}%. "
            f"Detected {class_counts.get('person', 0)} person(s), "
            f"{class_counts.get('vehicle', 0)} vehicle(s), "
            f"{class_counts.get('building', 0)} building(s)."
        )

        context.interpretation = ImageInterpretationOutput(
            item_id=media.item_id,
            filename=media.filename,
            detections=detections,
            class_counts=dict(class_counts),
            water_coverage_pct=water_pct,
            annotated_image_bytes=annotated_bytes,
            frames_analysed=frames_analysed,
            summary=summary,
            is_simulated=is_sim,
            cv_backend=backend_used,
        )

"""
Realtime Engine
===============
Standalone background engine that:
  1. Continuously reads frames from the camera
  2. Runs YOLOv8 person detection
  3. Runs ArcFace face recognition with multi-frame vote confirmation
  4. Automatically marks attendance when a face is confirmed
  5. Updates zone occupancy states
  6. Broadcasts snapshots to all connected WebSocket clients
  7. Publishes MQTT appliance commands (if enabled)

No Flask dependency — runs in a dedicated daemon thread with its own
asyncio bridge for WebSocket broadcasting.
"""

from __future__ import annotations
import base64
import time
import logging
import threading
import asyncio
from datetime import datetime
from typing import Callable, Optional

import cv2
import numpy as np

from config import Config
from services.detection_service import DetectionService
from services.face_service import FaceRecognitionService
from services.zone_service import ZoneService
from services import database as db
from services.mqtt_service import MQTTService

logger = logging.getLogger(__name__)


class RealtimeEngine:
    """
    Self-contained camera processing engine.
    Runs in a daemon thread — call start() to begin, stop() to halt.

    Parameters
    ----------
    config : Config class (or dict-like)
    broadcast_callback : async callable that receives a dict snapshot
    loop : asyncio event loop to schedule broadcasts on
    """

    def __init__(self, config, broadcast_callback: Callable = None, loop=None):
        self._config = config
        self._broadcast = broadcast_callback
        self._loop = loop

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None

        # Sub-services
        self.detector = DetectionService(self._as_dict(config))
        self.face_svc = FaceRecognitionService(self._as_dict(config))
        self.mqtt_svc = (
            MQTTService(self._as_dict(config))
            if getattr(config, "MQTT_ENABLED", False)
            else None
        )

        # Zone service — created after first frame (needs resolution)
        self.zone_svc: Optional[ZoneService] = None

        # Latest snapshot for immediate client push
        self.latest_snapshot: dict = {}

        # Pause detection (e.g. for registration flow)
        self.pause_detection = False

        # Stats
        self._frames_processed = 0
        self._faces_detected = 0
        self._attendance_marked = 0

    @staticmethod
    def _as_dict(config) -> dict:
        """Convert a Config class to dict for services that use .get()."""
        if isinstance(config, dict):
            return config
        return {
            k: getattr(config, k)
            for k in dir(config)
            if not k.startswith("_") and k.isupper()
        }

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    def start(self):
        """Launch the processing loop in a daemon thread."""
        if self._thread and self._thread.is_alive():
            logger.warning("Engine already running")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="RealtimeEngine")
        self._thread.start()

    def stop(self):
        """Signal the loop to stop and release camera."""
        self._stop_event.set()
        if self._cap:
            self._cap.release()
            self._cap = None
        if self._thread:
            self._thread.join(timeout=5)
        logger.info(
            "Engine stopped — %d frames, %d faces, %d attendance marks",
            self._frames_processed, self._faces_detected, self._attendance_marked,
        )

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ── Main loop ─────────────────────────────────────────────────────────────
    def _run_loop(self):
        logger.info("🎥 Realtime engine loop starting…")

        # Load enrolled face embeddings
        self._load_face_embeddings()
        self._open_camera()

        cfg = self._as_dict(self._config)
        interval = cfg.get("FRAME_SAMPLE_INTERVAL", 1.0)
        broadcast_interval = cfg.get("WEBSOCKET_BROADCAST_INTERVAL", 1.5)

        last_process_time = 0.0
        last_broadcast_time = 0.0
        last_snapshot_save = 0.0
        last_tick = time.monotonic()

        while not self._stop_event.is_set():
            now = time.monotonic()
            elapsed = now - last_tick
            last_tick = now

            # Re-open camera if lost
            if self._cap is None or not self._cap.isOpened():
                self._open_camera()
                if self._cap is None or not self._cap.isOpened():
                    time.sleep(2)
                    continue

            ret, frame = self._cap.read()
            if not ret or frame is None:
                logger.warning("Camera read failed — retrying in 1s")
                time.sleep(1)
                self._open_camera()
                continue
            self._store_latest_jpeg(frame)

            # Throttle processing to configured interval
            run_detection = False
            if now - last_process_time >= interval:
                run_detection = True
                last_process_time = now

            # ── Detection pipeline ────────────────────────────────────────────
            if not self.pause_detection and run_detection:
                detections = self.detector.detect_persons(frame)
                face_matches = self.face_svc.process_frame(frame)
                self._frames_processed += 1
                self._faces_detected += len(face_matches)
                self._cached_detections = detections
                self._cached_face_matches = face_matches
            elif self.pause_detection:
                self._cached_detections = []
                self._cached_face_matches = []
                
            detections = getattr(self, "_cached_detections", [])
            face_matches = getattr(self, "_cached_face_matches", [])

            # ── Zone update ───────────────────────────────────────────────────
            if self.zone_svc is None:
                h, w = frame.shape[:2]
                self.zone_svc = ZoneService(
                    frame_width=w, frame_height=h,
                    empty_confirm_delay=cfg.get("EMPTY_CONFIRM_DELAY", 180),
                )

            zone_states = self.zone_svc.update(detections, face_matches, elapsed)

            # ── Auto-mark attendance ──────────────────────────────────────────
            if not self.pause_detection and run_detection:
                for match in face_matches:
                    if match.get("newly_confirmed"):
                        zone_of_face = self._find_zone_for_match(match, zone_states)
                        db.upsert_attendance_standalone(
                            student_id=match["student_id"],
                            confidence=match["confidence"],
                            zone=zone_of_face or "A",
                        )
                        self._attendance_marked += 1
                        student = db.get_student_by_id_standalone(match["student_id"])
                        name = student["name"] if student else f"ID:{match['student_id']}"
                        logger.info(
                            "✅ AUTO-ATTENDANCE: %s (conf=%.2f, zone=%s)",
                            name, match["confidence"], zone_of_face,
                        )

            # ── Zone snapshot persistence (every 30s) ─────────────────────────
            if now - last_snapshot_save >= 30:
                last_snapshot_save = now
                for label, state in zone_states.items():
                    db.insert_zone_snapshot_standalone(
                        zone=label,
                        occupancy=state.occupancy,
                        ac_on=state.ac_on,
                        fan_on=state.fan_on,
                        light_on=state.light_on,
                    )

            # ── MQTT relay ────────────────────────────────────────────────────
            if self.mqtt_svc and run_detection:
                for label, state in zone_states.items():
                    self.mqtt_svc.publish_zone(label, state)

            # ── Broadcast via WebSocket ───────────────────────────────────────
            # Smoother stream when paused for registration
            current_broadcast_interval = 0.05 if self.pause_detection else broadcast_interval
            
            if now - last_broadcast_time >= current_broadcast_interval:
                last_broadcast_time = now
                snapshot = self._build_snapshot(zone_states, face_matches, frame)
                self.latest_snapshot = snapshot
                self._schedule_broadcast(snapshot)

        # Cleanup
        if self._cap:
            self._cap.release()
            self._cap = None
        logger.info("Realtime engine loop stopped")

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _open_camera(self):
        source = getattr(self._config, "CAMERA_SOURCE", 0)
        # Convert string "0" to int
        try:
            source = int(source)
        except (ValueError, TypeError):
            pass

        if self._cap:
            self._cap.release()

        self._cap = cv2.VideoCapture(source)
        fps = getattr(self._config, "CAMERA_FPS", 30)
        self._cap.set(cv2.CAP_PROP_FPS, fps)

        if not self._cap.isOpened():
            logger.error("Cannot open camera source: %s", source)
            self._cap = None
        else:
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            logger.info("Camera opened: %s @ %dFPS (%dx%d)", source, fps, w, h)

    def _load_face_embeddings(self):
        students = db.get_students_with_embeddings_standalone()
        for student in students:
            photo_path = student.get("photo_path")
            if not photo_path:
                continue
            try:
                import os
                if not os.path.exists(photo_path):
                    continue
                img = cv2.imread(photo_path)
                if img is None:
                    continue
                rebuilt = self.face_svc.extract_embedding_from_image(img)
                if rebuilt is not None and len(rebuilt) != len(student.get("embedding", [])):
                    student["embedding"] = rebuilt.tolist()
                    db.update_student_embedding_standalone(student["id"], student["embedding"])
                    logger.info("Rebuilt face embedding for %s from saved photo", student["id"])
            except Exception as e:
                logger.debug("Could not rebuild embedding for %s: %s", student.get("id"), e)
        self.face_svc.load_enrolled_students(students)
        logger.info("Loaded %d student embeddings into face service", len(students))

    def reload_embeddings(self):
        """Public method to hot-reload embeddings after enrollment."""
        self._load_face_embeddings()

    def get_latest_jpeg(self) -> bytes | None:
        """Return the most recent camera frame encoded as JPEG."""
        with self._frame_lock:
            return self._latest_jpeg

    def _store_latest_jpeg(self, frame):
        try:
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            with self._frame_lock:
                self._latest_jpeg = buf.tobytes()
        except Exception as e:
            logger.debug("Latest frame encode failed: %s", e)

    @staticmethod
    def _find_zone_for_match(match: dict, zone_states) -> str | None:
        for label, state in zone_states.items():
            if state.occupancy > 0 and match["student_id"] in state.student_ids:
                return label
        return None

    @staticmethod
    def _normalise_bbox(bbox) -> dict | None:
        if bbox is None:
            return None
        if isinstance(bbox, dict):
            try:
                return {
                    "x1": int(bbox["x1"]),
                    "y1": int(bbox["y1"]),
                    "x2": int(bbox["x2"]),
                    "y2": int(bbox["y2"]),
                }
            except (KeyError, TypeError, ValueError):
                return None
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            try:
                return {
                    "x1": int(bbox[0]),
                    "y1": int(bbox[1]),
                    "x2": int(bbox[2]),
                    "y2": int(bbox[3]),
                }
            except (TypeError, ValueError):
                return None
        return None

    def _build_snapshot(self, zone_states, face_matches: list[dict], frame=None) -> dict:
        enriched_matches = []
        for m in face_matches:
            entry = {k: m[k] for k in ("student_id", "confidence", "cx", "cy")}
            if "bbox" in m:
                bbox = self._normalise_bbox(m["bbox"])
                if bbox:
                    entry["bbox"] = bbox
            student = db.get_student_by_id_standalone(m["student_id"])
            if student:
                entry["name"] = student["name"]
                entry["roll_number"] = student["roll_number"]
            if self.zone_svc:
                entry["zone"] = self.zone_svc._centroid_to_zone(m["cx"], m["cy"])
            enriched_matches.append(entry)

        detections = getattr(self, "_cached_detections", [])

        payload = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "zones": [s.to_dict() for s in zone_states.values()],
            "face_matches": enriched_matches,
            "detections": detections,
            "total_occupancy": sum(s.occupancy for s in zone_states.values()),
            "engine_stats": {
                "frames_processed": self._frames_processed,
                "faces_detected": self._faces_detected,
                "attendance_marked": self._attendance_marked,
            },
        }

        # Encode JPEG thumbnail for live preview with detection overlays
        if frame is not None:
            try:
                h, w = frame.shape[:2]
                payload["frame_size"] = {"width": w, "height": h}
                
                # Draw detections on frame
                frame_copy = frame.copy()
                for det in detections:
                    x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
                    # Draw bounding box (cyan for person detection)
                    cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (255, 255, 0), 2)
                
                # Draw face matches with labels and confidence
                for match in enriched_matches:
                    if "bbox" in match:
                        bbox = match["bbox"]
                        x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
                        confidence = match["confidence"]
                        name = match.get("name", f"ID:{match['student_id']}")
                        
                        # Draw face bounding box (green for identified face)
                        cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Draw name and confidence label
                        label = f"{name} ({confidence:.2f})"
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        font_scale = 0.6
                        thickness = 1
                        text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
                        
                        # Background for text
                        label_y = max(y1 - 8, text_size[1] + 5)
                        cv2.rectangle(frame_copy, (x1, label_y - text_size[1] - 5),
                                    (x1 + text_size[0] + 5, label_y + 5),
                                    (0, 255, 0), -1)
                        cv2.putText(frame_copy, label, (x1 + 3, label_y),
                                  font, font_scale, (0, 0, 0), thickness)
                
                # Resize for web preview
                if w > 640:
                    thumb = cv2.resize(frame_copy, (640, int(h * 640 / w)))
                else:
                    thumb = frame_copy
                    
                _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
                payload["frame_b64"] = base64.b64encode(buf).decode("ascii")
            except Exception as e:
                logger.debug("Frame drawing error: %s", e)

        return payload

    def _schedule_broadcast(self, snapshot: dict):
        """Thread-safe broadcast to asyncio WebSocket clients."""
        if self._broadcast and self._loop:
            try:
                asyncio.run_coroutine_threadsafe(self._broadcast(snapshot), self._loop)
            except Exception as e:
                logger.debug("Broadcast error: %s", e)

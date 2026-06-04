"""
Camera Service
==============
Background thread that:
  1. Reads frames from the camera at the configured interval
  2. Runs person detection (YOLOv8)
  3. Runs face recognition (ArcFace)
  4. Updates zone states
  5. Persists attendance to the database
  6. Broadcasts live state via Socket.IO (every 2 s)
  7. Publishes appliance commands via MQTT (if enabled)
"""

from __future__ import annotations
import base64
import time
import logging
import threading
from datetime import datetime

import cv2
import numpy as np

from config import Config
from services.detection_service import DetectionService
from services.face_service import FaceRecognitionService
from services.zone_service import ZoneService
from services import database as db
from services.mqtt_service import MQTTService

logger = logging.getLogger(__name__)


class CameraService:
    """
    Instantiated once at startup.  Call `run_loop()` in a background thread.
    """

    def __init__(self, app, socketio):
        self.app       = app
        self.socketio  = socketio
        self.config    = app.config

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()           # NEW: for browser camera takeover
        self._cap: cv2.VideoCapture | None = None

        # Sub-services
        self.detector = DetectionService(app.config)
        self.face_svc = FaceRecognitionService(app.config)
        self.mqtt_svc = MQTTService(app.config) if app.config.get("MQTT_ENABLED") else None

        # Zone service is initialised after we know the frame size
        self.zone_svc: ZoneService | None = None

        # Latest snapshot (thread-safe via GIL for simple dict assignment)
        self.latest_snapshot: dict = {}

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    def run_loop(self):
        """Main background loop — runs forever until stop() is called."""
        logger.info("CameraService loop starting")

        with self.app.app_context():
            self._load_face_embeddings()
            self._open_camera()

            interval = self.config.get("FRAME_SAMPLE_INTERVAL", 1.5)
            broadcast_interval = self.config.get("WEBSOCKET_BROADCAST_INTERVAL", 2.0)
            last_snapshot_time = 0.0
            last_broadcast_time = 0.0
            last_tick = time.monotonic()

            while not self._stop_event.is_set():
                now    = time.monotonic()
                elapsed = now - last_tick
                last_tick = now

                # ── If paused, release camera and sleep ──────────────────
                if self._pause_event.is_set():
                    if self._cap:
                        self._cap.release()
                        self._cap = None
                    time.sleep(0.5)
                    continue

                # Re-open camera if needed (after resume)
                if self._cap is None or not self._cap.isOpened():
                    self._open_camera()

                ret, frame = self._cap.read() if self._cap else (False, None)
                if not ret or frame is None:
                    logger.warning("Camera read failed — retrying in 2 s")
                    time.sleep(2)
                    self._open_camera()
                    continue

                # Throttle processing to configured interval
                if now - last_snapshot_time < interval:
                    time.sleep(0.05)
                    continue
                last_snapshot_time = now

                # ── Detection ────────────────────────────────────────────────
                detections   = self.detector.detect_persons(frame)
                face_matches = self.face_svc.process_frame(frame)

                # ── Zone update ──────────────────────────────────────────────
                if self.zone_svc is None:
                    h, w = frame.shape[:2]
                    self.zone_svc = ZoneService(
                        frame_width=w, frame_height=h,
                        empty_confirm_delay=self.config.get("EMPTY_CONFIRM_DELAY", 180),
                    )

                zone_states = self.zone_svc.update(detections, face_matches, elapsed)

                # ── Persist attendance ───────────────────────────────────────
                for match in face_matches:
                    if match.get("newly_confirmed"):
                        zone_of_face = self._find_zone_for_match(match, zone_states)
                        db.upsert_attendance(
                            student_id=match["student_id"],
                            confidence=match["confidence"],
                            zone=zone_of_face or "A",
                        )
                        logger.info(
                            "Attendance marked — student_id=%d  zone=%s  conf=%.2f",
                            match["student_id"], zone_of_face, match["confidence"],
                        )

                # ── Persist zone snapshot (every 30 s to avoid DB bloat) ────
                if int(now) % 30 == 0:
                    for label, state in zone_states.items():
                        db.insert_zone_snapshot(
                            zone=label,
                            occupancy=state.occupancy,
                            ac_on=state.ac_on,
                            fan_on=state.fan_on,
                            light_on=state.light_on,
                        )

                # ── MQTT relay commands ──────────────────────────────────────
                if self.mqtt_svc:
                    for label, state in zone_states.items():
                        self.mqtt_svc.publish_zone(label, state)

                # ── Build broadcast payload ──────────────────────────────────
                snapshot = self._build_snapshot(zone_states, face_matches, frame)
                self.latest_snapshot = snapshot

                # ── Socket.IO broadcast (every N seconds) ────────────────────
                if now - last_broadcast_time >= broadcast_interval:
                    last_broadcast_time = now
                    self.socketio.emit("classroom_update", snapshot)

        logger.info("CameraService loop stopped")

    def stop(self):
        self._stop_event.set()
        if self._cap:
            self._cap.release()

    def pause(self):
        """Release camera so browser can use it."""
        self._pause_event.set()
        if self._cap:
            self._cap.release()
            self._cap = None
        logger.info("CameraService PAUSED — camera released for browser")

    def resume(self):
        """Re-acquire camera after browser is done."""
        self._pause_event.clear()
        logger.info("CameraService RESUMED — will re-open camera")

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _open_camera(self):
        source = self.config.get("CAMERA_SOURCE", 0)
        if self._cap:
            self._cap.release()
        self._cap = cv2.VideoCapture(source)
        fps = self.config.get("CAMERA_FPS", 30)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        if not self._cap.isOpened():
            logger.error("Cannot open camera source: %s", source)
        else:
            logger.info("Camera opened: %s @ %d FPS", source, fps)

    def _load_face_embeddings(self):
        students = db.get_students_with_embeddings()
        self.face_svc.load_enrolled_students(students)
        logger.info("Loaded %d student embeddings into face service", len(students))

    @staticmethod
    def _find_zone_for_match(match: dict, zone_states) -> str | None:
        """Return which zone label a face centroid falls into."""
        cx, cy = match["cx"], match["cy"]
        for label, state in zone_states.items():
            # Re-use zone bounds from zone_svc — simple centroid check
            if state.occupancy > 0 and match["student_id"] in state.student_ids:
                return label
        return None

    def _build_snapshot(self, zone_states, face_matches: list[dict],
                        frame=None) -> dict:
        # Enrich face matches with student names
        enriched_matches = []
        for m in face_matches:
            entry = {k: m[k] for k in ("student_id", "confidence", "cx", "cy")}
            student = db.get_student_by_id(m["student_id"])
            if student:
                entry["name"] = student["name"]
                entry["roll_number"] = student["roll_number"]
            enriched_matches.append(entry)

        payload = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "zones": [s.to_dict() for s in zone_states.values()],
            "face_matches": enriched_matches,
            "total_occupancy": sum(s.occupancy for s in zone_states.values()),
        }

        # Encode a small JPEG thumbnail for live preview
        if frame is not None:
            try:
                thumb = cv2.resize(frame, (320, 240))
                _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 60])
                payload["frame_b64"] = base64.b64encode(buf).decode("ascii")
            except Exception:
                pass

        return payload
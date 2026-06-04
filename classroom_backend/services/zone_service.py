"""
Zone Service
============
Divides a video frame into 4 equal-area quadrants and maps
person bounding-box centroids to zone labels A / B / C / D.

Layout (looking at the frame):
    ┌───────────┬───────────┐
    │     A     │     B     │
    ├───────────┼───────────┤
    │     C     │     D     │
    └───────────┴───────────┘
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Literal

logger = logging.getLogger(__name__)

ZoneLabel = Literal["A", "B", "C", "D"]


@dataclass
class ZoneBounds:
    """Pixel-space bounding box for one zone."""
    label: ZoneLabel
    x1: int
    y1: int
    x2: int
    y2: int

    def contains_centroid(self, cx: float, cy: float) -> bool:
        return self.x1 <= cx < self.x2 and self.y1 <= cy < self.y2

    def to_dict(self) -> dict:
        return {
            "zone": self.label,
            "x1": self.x1, "y1": self.y1,
            "x2": self.x2, "y2": self.y2,
        }


@dataclass
class ZoneState:
    """Runtime state for a single zone."""
    label: ZoneLabel
    occupancy: int = 0
    ac_on: bool = False
    fan_on: bool = False
    light_on: bool = False
    student_ids: list[int] = field(default_factory=list)
    # Seconds this zone has been continuously empty (for delayed shutdown)
    empty_seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            "zone":        self.label,
            "occupancy":   self.occupancy,
            "ac_on":       self.ac_on,
            "fan_on":      self.fan_on,
            "light_on":    self.light_on,
            "student_ids": self.student_ids,
            "empty_seconds": round(self.empty_seconds, 1),
            "status":      "occupied" if self.occupancy > 0 else "empty",
        }


class ZoneService:
    """
    Stateful zone manager.

    Usage:
        zs = ZoneService(frame_width=1920, frame_height=1080)
        states = zs.update(detections, face_matches)
    """

    ZONES: list[ZoneLabel] = ["A", "B", "C", "D"]

    def __init__(self, frame_width: int = 1920, frame_height: int = 1080,
                 empty_confirm_delay: int = 180):
        self.frame_width  = frame_width
        self.frame_height = frame_height
        self.empty_confirm_delay = empty_confirm_delay

        # Build static zone bounds once
        self.bounds: dict[ZoneLabel, ZoneBounds] = self._build_bounds()
        # Mutable zone states
        self.states: dict[ZoneLabel, ZoneState] = {
            z: ZoneState(label=z) for z in self.ZONES
        }
        logger.info(
            "ZoneService initialised — frame %dx%d, zones: %s",
            frame_width, frame_height, self.bounds,
        )

    # ── Internal ──────────────────────────────────────────────────────────────
    def _build_bounds(self) -> dict[ZoneLabel, ZoneBounds]:
        w, h = self.frame_width, self.frame_height
        half_w, half_h = w // 2, h // 2
        return {
            "A": ZoneBounds("A", 0,      0,      half_w, half_h),
            "B": ZoneBounds("B", half_w, 0,      w,      half_h),
            "C": ZoneBounds("C", 0,      half_h, half_w, h),
            "D": ZoneBounds("D", half_w, half_h, w,      h),
        }

    def _centroid_to_zone(self, cx: float, cy: float) -> ZoneLabel | None:
        for label, bounds in self.bounds.items():
            if bounds.contains_centroid(cx, cy):
                return label
        logger.warning("Centroid (%.1f, %.1f) outside all zones", cx, cy)
        return None

    def _appliance_decision(self, state: ZoneState, elapsed: float) -> ZoneState:
        """
        Real-time appliance control based on occupancy:
        - Turn appliances ON immediately when zone is occupied (occupancy > 0)
        - Turn appliances OFF immediately when zone becomes empty (occupancy == 0)
        - Track empty duration for status display (does not affect appliance state)
        """
        if state.occupancy > 0:
            # Zone is occupied — appliances ON immediately
            state.empty_seconds = 0.0
            state.ac_on    = True
            state.fan_on   = True
            state.light_on = True
        else:
            # Zone is empty — appliances OFF immediately (no delay)
            state.empty_seconds += elapsed
            state.ac_on    = False
            state.fan_on   = False
            state.light_on = False
        return state

    # ── Public API ────────────────────────────────────────────────────────────
    def update(
        self,
        detections: list[dict],
        face_matches: list[dict] | None = None,
        elapsed: float = 1.5,
    ) -> dict[ZoneLabel, ZoneState]:
        """
        Process one frame's worth of detections and return updated zone states.

        Parameters
        ----------
        detections : list of dicts with keys:
            x1, y1, x2, y2 — bounding box in pixels
            confidence      — float 0-1
        face_matches : list of dicts with keys:
            student_id, confidence, cx, cy — face centroid
        elapsed : seconds since last update (for empty-timer accumulation)
        """
        # Reset per-frame counts
        zone_occupancy: dict[ZoneLabel, int]        = {z: 0  for z in self.ZONES}
        zone_students:  dict[ZoneLabel, list[int]]  = {z: [] for z in self.ZONES}

        # Map each person's centroid to a zone
        for det in detections:
            cx = (det["x1"] + det["x2"]) / 2
            cy = (det["y1"] + det["y2"]) / 2
            zone = self._centroid_to_zone(cx, cy)
            if zone:
                zone_occupancy[zone] += 1

        # Map face-match results to zones
        if face_matches:
            for match in face_matches:
                zone = self._centroid_to_zone(match["cx"], match["cy"])
                if zone and match["student_id"] not in zone_students[zone]:
                    zone_students[zone].append(match["student_id"])

        # Update state objects
        for label in self.ZONES:
            s = self.states[label]
            s.occupancy    = zone_occupancy[label]
            s.student_ids  = zone_students[label]
            self.states[label] = self._appliance_decision(s, elapsed)

        return self.states

    def get_all_states(self) -> list[dict]:
        return [s.to_dict() for s in self.states.values()]

    def get_zone_bounds(self) -> list[dict]:
        return [b.to_dict() for b in self.bounds.values()]

    def resize(self, new_width: int, new_height: int):
        """Call this if the camera resolution changes at runtime."""
        self.frame_width  = new_width
        self.frame_height = new_height
        self.bounds       = self._build_bounds()
        logger.info("Zone bounds recalculated for %dx%d", new_width, new_height)
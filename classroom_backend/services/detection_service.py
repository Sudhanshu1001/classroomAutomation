"""
Detection Service
=================
Wraps YOLOv8 (Ultralytics) for person-only detection.
Falls back to a mock generator when ultralytics is not installed,
so the rest of the stack can be tested without a GPU.

Install:
    pip install ultralytics opencv-python
"""

from __future__ import annotations
import logging

logger = logging.getLogger(__name__)

# ── Model singleton ──────────────────────────────────────────────────────────
_yolo_model = None


def _get_yolo(model_path: str = "yolov8n.pt"):
    global _yolo_model
    if _yolo_model is None:
        try:
            from ultralytics import YOLO
            _yolo_model = YOLO(model_path)
            logger.info("YOLOv8 model loaded from '%s'", model_path)
        except ImportError:
            logger.warning(
                "ultralytics not installed — detection running in MOCK mode. "
                "Install: pip install ultralytics"
            )
    return _yolo_model


class DetectionService:
    """
    Wraps YOLO person detection.

    Returns per-frame:
        [{'x1','y1','x2','y2','confidence'}, ...]
    """

    def __init__(self, config):
        self.model_path       = config.get("YOLO_MODEL", "yolov8n.pt")
        self.confidence_thresh = config.get("YOLO_CONFIDENCE", 0.5)
        self.person_class_id  = config.get("YOLO_PERSON_CLASS_ID", 0)

    def detect_persons(self, bgr_frame: np.ndarray) -> list[dict]:
        """
        Run YOLOv8 on a single BGR frame.
        Returns only 'person' class detections above the confidence threshold.
        """
        model = _get_yolo(self.model_path)

        if model is None:
            return self._mock_detections(bgr_frame)

        results = model(
            bgr_frame,
            classes=[self.person_class_id],
            conf=self.confidence_thresh,
            verbose=False,
        )

        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf            = float(box.conf[0])
                detections.append({
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "confidence": round(conf, 4),
                })

        logger.debug("Detected %d person(s)", len(detections))
        return detections

    # ── Mock mode ─────────────────────────────────────────────────────────────
    def _mock_detections(self, frame: np.ndarray) -> list[dict]:
        """
        Return no detections when YOLO is unavailable.

        The dashboard uses person detections to control real appliances, so a
        simulated person must never turn AC/fan/light on in production.
        """
        logger.debug("YOLO unavailable: reporting zero real person detections")
        return []

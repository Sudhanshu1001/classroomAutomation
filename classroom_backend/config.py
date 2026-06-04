"""
Configuration — all tuneable constants in one place.
Override via environment variables for production.
No Flask dependency.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    # ── Server ───────────────────────────────────────────────────────────────
    SECRET_KEY = os.getenv("SECRET_KEY", "change-me-in-production")
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"

    # ── Database ─────────────────────────────────────────────────────────────
    DATABASE_PATH = os.getenv(
        "DATABASE_PATH", os.path.join(BASE_DIR, "data", "db", "classroom.db")
    )

    # ── Camera ───────────────────────────────────────────────────────────────
    # 0 = default webcam; replace with RTSP URL for IP camera
    # e.g. "rtsp://admin:password@192.168.1.100:554/stream"
    CAMERA_SOURCE = os.getenv("CAMERA_SOURCE", 0)
    FRAME_SAMPLE_INTERVAL = float(os.getenv("FRAME_SAMPLE_INTERVAL", "0.1"))   # seconds between processing
    CAMERA_FPS = int(os.getenv("CAMERA_FPS", "30"))
    WEBSOCKET_BROADCAST_INTERVAL = float(os.getenv("WS_BROADCAST_INTERVAL", "0.1"))  # seconds

    # ── Zone ─────────────────────────────────────────────────────────────────
    ZONE_NAMES = ["A", "B", "C", "D"]   # top-left, top-right, bottom-left, bottom-right
    # Seconds an empty zone must remain empty before appliances turn off
    EMPTY_CONFIRM_DELAY = int(os.getenv("EMPTY_CONFIRM_DELAY", "180"))  # 3 min

    # ── Detection ────────────────────────────────────────────────────────────
    YOLO_MODEL = os.getenv("YOLO_MODEL", "yolov8n.pt")          # nano — fast on Pi
    YOLO_CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.5"))
    YOLO_PERSON_CLASS_ID = 0                                     # COCO class 0 = person

    # ── Face recognition ─────────────────────────────────────────────────────
    FACE_RECOGNITION_MODEL = os.getenv("FACE_MODEL", "buffalo_sc")   # insightface model
    FACE_SIMILARITY_THRESHOLD = float(os.getenv("FACE_THRESHOLD", "0.55"))
    # How many consecutive frame matches before marking present
    FACE_VOTE_WINDOW = int(os.getenv("FACE_VOTE_WINDOW", "3"))
    # Directory where enrollment face images are stored
    FACES_DIR = os.path.join(BASE_DIR, "data", "faces")

    # ── Appliance defaults ────────────────────────────────────────────────────
    # Pre-cool minutes before scheduled class
    PRECOOL_MINUTES = int(os.getenv("PRECOOL_MINUTES", "10"))
    # Linger minutes after class ends
    LINGER_MINUTES = int(os.getenv("LINGER_MINUTES", "5"))

    # ── MQTT (optional hardware relay) ───────────────────────────────────────
    MQTT_ENABLED = os.getenv("MQTT_ENABLED", "false").lower() == "true"
    MQTT_BROKER = os.getenv("MQTT_BROKER", "localhost")
    MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
    MQTT_TOPIC_PREFIX = os.getenv("MQTT_TOPIC_PREFIX", "classroom/zone")

    # ── Analytics ────────────────────────────────────────────────────────────
    # Watts consumed per appliance type (for energy estimation)
    WATT_AC    = int(os.getenv("WATT_AC",    "1500"))
    WATT_FAN   = int(os.getenv("WATT_FAN",   "75"))
    WATT_LIGHT = int(os.getenv("WATT_LIGHT", "40"))
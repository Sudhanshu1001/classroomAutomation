"""
Face Detection Routes  —  /api/detect
======================================
POST /api/detect/faces     — detect and match faces from a frame
"""

from __future__ import annotations
import logging
import io
import numpy as np
from flask import Blueprint, request, jsonify, current_app
import cv2

from services import database as db
from services.face_service import FaceRecognitionService, cosine_similarity

logger = logging.getLogger(__name__)
detect_bp = Blueprint("detect", __name__)


def _get_face_service() -> FaceRecognitionService:
    """Get the face recognition service from app extensions."""
    cam = current_app.extensions.get("camera_service")
    if cam:
        return cam.face_svc
    return FaceRecognitionService(current_app.config)


@detect_bp.post("/faces")
def detect_and_match_faces():
    """
    Receive a frame (JPEG), detect faces, and match against enrolled students.
    If confidence > threshold, automatically mark attendance.

    Form-data:
        frame (file) — JPEG image from camera

    Returns:
    {
        "matches": [
            {
                "student_id": 1,
                "student_name": "Alice",
                "roll_number": "CS001",
                "confidence": 0.95,
                "marked": true
            }, ...
        ],
        "timestamp": "2024-08-01T10:30:45Z"
    }
    """
    frame_file = request.files.get("frame")
    if not frame_file:
        return jsonify({"error": "No frame provided"}), 400

    try:
        # Read frame from file
        frame_data = np.frombuffer(frame_file.read(), dtype=np.uint8)
        bgr_frame = cv2.imdecode(frame_data, cv2.IMREAD_COLOR)

        if bgr_frame is None:
            return jsonify({"error": "Invalid image data"}), 400

        # Get face service
        face_svc = _get_face_service()

        # Extract embeddings from detected faces
        faces = face_svc.get_faces_from_frame(bgr_frame)
        if not faces:
            return jsonify({"matches": [], "timestamp": None}), 200

        # Load enrolled students if not already loaded
        if not face_svc._enrolled:
            students = db.get_students_with_embeddings()
            face_svc.load_enrolled_students(students)

        if not face_svc._enrolled:
            return jsonify({"matches": [], "timestamp": None}), 200

        # Match each detected face against enrolled students
        matches = []
        threshold = face_svc.threshold  # 0.6 default

        for face_data in faces:
            face_embedding = face_data.get("embedding")
            if face_embedding is None:
                continue

            best_match = None
            best_confidence = 0

            for student_id, enrolled_embedding in face_svc._enrolled.items():
                sim = cosine_similarity(face_embedding, enrolled_embedding)
                if sim > best_confidence:
                    best_confidence = sim
                    best_match = student_id

            # If match is above threshold, record it
            if best_match and best_confidence > threshold:
                student = db.get_student_by_id(best_match)
                if student:
                    # Auto-mark attendance
                    db.upsert_attendance(
                        student_id=best_match,
                        confidence=float(best_confidence),
                        zone="A",  # could extract from face position
                    )

                    matches.append({
                        "student_id": best_match,
                        "student_name": student["name"],
                        "roll_number": student["roll_number"],
                        "confidence": round(float(best_confidence), 4),
                        "marked": True,
                    })

        from datetime import datetime
        return jsonify({
            "matches": matches,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }), 200

    except Exception as e:
        logger.error("Face detection error: %s", e)
        return jsonify({"error": str(e)}), 500

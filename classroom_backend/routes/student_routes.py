"""
Student Routes  —  /api/students
=================================
GET    /api/students/               — list all students
POST   /api/students/enroll         — enroll new student (with photo)
GET    /api/students/<id>           — get one student
DELETE /api/students/<id>           — remove student
POST   /api/students/<id>/photo     — add enrollment photo (re-trains embedding)
"""

from __future__ import annotations
import os
import logging
import numpy as np
from flask import Blueprint, jsonify, request, current_app

from services import database as db
from services.face_service import FaceRecognitionService

logger = logging.getLogger(__name__)
student_bp = Blueprint("students", __name__)


def _face_svc() -> FaceRecognitionService:
    cam = current_app.extensions.get("camera_service")
    if cam:
        return cam.face_svc
    # Standalone (no camera) — create a temporary service for enrollment
    return FaceRecognitionService(current_app.config)


# ── GET /api/students/ ────────────────────────────────────────────────────────
@student_bp.get("/")
def list_students():
    students = db.get_all_students()
    return jsonify({"students": students, "count": len(students)}), 200


# ── GET /api/students/<id> ────────────────────────────────────────────────────
@student_bp.get("/<int:student_id>")
def get_student(student_id: int):
    student = db.get_student_by_id(student_id)
    if not student:
        return jsonify({"error": "Student not found"}), 404
    student.pop("embedding", None)   # never expose raw embedding via API
    return jsonify(student), 200


# ── POST /api/students/enroll ─────────────────────────────────────────────────
@student_bp.post("/enroll")
def enroll_student():
    """
    Enroll a new student and generate their face embedding from an uploaded photo.

    Form-data fields:
        name        (str, required)
        roll_number (str, required)
        photo       (file, optional — JPEG/PNG)

    Returns: { student_id, name, roll_number, has_embedding }
    """
    name        = request.form.get("name", "").strip()
    roll_number = request.form.get("roll_number", "").strip()

    if not name or not roll_number:
        return jsonify({"error": "name and roll_number are required"}), 400

    # Check uniqueness
    existing = [s for s in db.get_all_students() if s["roll_number"] == roll_number]
    if existing:
        return jsonify({"error": f"roll_number '{roll_number}' already enrolled"}), 409

    # Save photo if provided
    photo_path = None
    embedding  = None
    photo_file = request.files.get("photo")

    if photo_file:
        faces_dir = current_app.config.get("FACES_DIR",
                        os.path.join(current_app.root_path, "data", "faces"))
        os.makedirs(faces_dir, exist_ok=True)

        # Temporary filename — renamed after we have student_id
        temp_path = os.path.join(faces_dir, f"temp_{roll_number}.jpg")
        photo_file.save(temp_path)

        # Extract embedding
        import cv2
        img = cv2.imread(temp_path)
        if img is not None:
            svc = _face_svc()
            embedding = svc.enroll_student_from_images(0, [img])  # id=0 placeholder

    # Insert into DB
    student_id = db.insert_student(name, roll_number, photo_path)

    # Rename saved photo to final path
    if photo_file and os.path.exists(temp_path):
        final_path = os.path.join(
            os.path.dirname(temp_path), f"student_{student_id}.jpg"
        )
        os.rename(temp_path, final_path)
        db.get_db  # keep reference
        import sqlite3
        # Update photo_path
        from flask import current_app as app
        conn = sqlite3.connect(app.config["DATABASE_PATH"])
        conn.execute("UPDATE students SET photo_path=? WHERE id=?", (final_path, student_id))
        conn.commit()
        conn.close()
        photo_path = final_path

    # Persist embedding
    if embedding is not None:
        db.update_student_embedding(student_id, embedding)
        # Push into running face service
        svc = _face_svc()
        svc._enrolled[student_id] = np.array(embedding, dtype=np.float32)

    return jsonify({
        "student_id":    student_id,
        "name":          name,
        "roll_number":   roll_number,
        "has_embedding": embedding is not None,
        "photo_path":    photo_path,
    }), 201


# ── POST /api/students/<id>/photo ─────────────────────────────────────────────
@student_bp.post("/<int:student_id>/photo")
def add_enrollment_photo(student_id: int):
    """
    Upload additional photos to improve embedding accuracy.
    Each call appends one more face sample, then recomputes the average embedding.

    Form-data: photos (multiple files OK)
    """
    student = db.get_student_by_id(student_id)
    if not student:
        return jsonify({"error": "Student not found"}), 404

    photo_files = request.files.getlist("photos")
    if not photo_files:
        return jsonify({"error": "No photos uploaded"}), 400

    import cv2
    images = []
    for f in photo_files:
        tmp = f.read()
        arr = np.frombuffer(tmp, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            images.append(img)

    if not images:
        return jsonify({"error": "Could not decode any uploaded image"}), 422

    svc      = _face_svc()
    embedding = svc.enroll_student_from_images(student_id, images)

    if embedding is None:
        return jsonify({"error": "No face detected in uploaded images"}), 422

    db.update_student_embedding(student_id, embedding)
    return jsonify({
        "student_id":    student_id,
        "has_embedding": True,
        "samples_used":  len(images),
    }), 200


# ── DELETE /api/students/<id> ─────────────────────────────────────────────────
@student_bp.delete("/<int:student_id>")
def delete_student(student_id: int):
    student = db.get_student_by_id(student_id)
    if not student:
        return jsonify({"error": "Student not found"}), 404

    from contextlib import suppress
    with suppress(Exception):
        svc = _face_svc()
        svc._enrolled.pop(student_id, None)

    from services.database import get_db
    with get_db() as conn:
        conn.execute("DELETE FROM attendance_log WHERE student_id=?", (student_id,))
        conn.execute("DELETE FROM students WHERE id=?", (student_id,))

    return jsonify({"deleted": student_id}), 200
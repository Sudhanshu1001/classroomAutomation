"""
Attendance Routes  —  /api/attendance
======================================
GET  /api/attendance/today         — today's full attendance sheet
GET  /api/attendance/summary       — present / absent counts
GET  /api/attendance/<date>        — attendance for a specific date (YYYY-MM-DD)
POST /api/attendance/mark          — manually mark a student present
DELETE /api/attendance/<date>/<sid> — remove a record
"""

from __future__ import annotations
import re
import logging
from datetime import date, datetime
from flask import Blueprint, jsonify, request

from services import database as db

logger = logging.getLogger(__name__)
attendance_bp = Blueprint("attendance", __name__)

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _validate_date(d: str) -> bool:
    if not DATE_RE.match(d):
        return False
    try:
        datetime.strptime(d, "%Y-%m-%d")
        return True
    except ValueError:
        return False


# ── GET /api/attendance/ ──────────────────────────────────────────────────────
@attendance_bp.get("/")
def list_attendance():
    """List all attendance records (paginated, most recent first)."""
    page = request.args.get("page", 1, type=int)
    limit = request.args.get("limit", 100, type=int)
    offset = (page - 1) * limit
    
    records = db.get_all_attendance_records(limit, offset)
    return jsonify({"attendance": records, "page": page, "limit": limit}), 200


# ── GET /api/attendance/recent ────────────────────────────────────────────────
@attendance_bp.get("/recent")
def recent_attendance():
    """Return the N most recently marked attendance entries (for live feed)."""
    limit = request.args.get("limit", 10, type=int)
    records = db.get_recent_attendance(min(limit, 50))
    return jsonify({"recent": records, "count": len(records)}), 200


# ── GET /api/attendance/today ─────────────────────────────────────────────────
@attendance_bp.get("/today")
def attendance_today():
    """
    Full attendance sheet for today.

    Response:
    {
        "date": "2024-08-01",
        "attendance": [
            {
                "student_id": 1,
                "name": "Alice",
                "roll_number": "CS001",
                "status": "Present",
                "first_seen_at": "2024-08-01T09:04:11",
                "last_seen_at":  "2024-08-01T10:45:02",
                "confidence": 0.87,
                "zone": "B"
            }, ...
        ],
        "summary": { "total": 10, "present": 7, "absent": 3 }
    }
    """
    today  = date.today().isoformat()
    sheet  = db.get_attendance_for_date(today)
    summary = db.get_attendance_summary()
    return jsonify({"date": today, "attendance": sheet, "summary": summary}), 200


# ── GET /api/attendance/summary ───────────────────────────────────────────────
@attendance_bp.get("/summary")
def attendance_summary():
    summary = db.get_attendance_summary()
    return jsonify(summary), 200


# ── GET /api/attendance/<date> ────────────────────────────────────────────────
@attendance_bp.get("/<string:target_date>")
def attendance_by_date(target_date: str):
    if not _validate_date(target_date):
        return jsonify({"error": "Invalid date format — use YYYY-MM-DD"}), 400

    sheet = db.get_attendance_for_date(target_date)
    return jsonify({"date": target_date, "attendance": sheet, "count": len(sheet)}), 200


# ── POST /api/attendance/ and /api/attendance/mark ──────────────────────────
@attendance_bp.post("/")
@attendance_bp.post("/mark")
def mark_attendance():
    """
    Manually mark a student present.

    JSON body: { "student_id": 3, "confidence": 1.0, "zone": "A" }
    """
    body = request.get_json(silent=True) or {}
    student_id = body.get("student_id")
    confidence = float(body.get("confidence", 1.0))
    zone       = body.get("zone", "A")

    if not student_id:
        return jsonify({"error": "student_id is required"}), 400

    student = db.get_student_by_id(student_id)
    if not student:
        return jsonify({"error": "Student not found"}), 404

    db.upsert_attendance(student_id, confidence, zone)
    return jsonify({
        "marked": True,
        "student_id": student_id,
        "date": date.today().isoformat(),
        "zone": zone,
    }), 200


# ── DELETE /api/attendance/<date>/<student_id> ────────────────────────────────
@attendance_bp.delete("/<string:target_date>/<int:student_id>")
def delete_attendance_record(target_date: str, student_id: int):
    if not _validate_date(target_date):
        return jsonify({"error": "Invalid date format"}), 400

    from services.database import get_db
    with get_db() as conn:
        conn.execute(
            "DELETE FROM attendance_log WHERE student_id=? AND session_date=?",
            (student_id, target_date),
        )
    return jsonify({"deleted": True, "student_id": student_id, "date": target_date}), 200
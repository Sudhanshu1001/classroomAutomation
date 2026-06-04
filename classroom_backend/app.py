"""
AI-Powered Classroom Automation System
Standalone Backend — No Flask dependency
Uses asyncio + aiohttp + WebSockets for real-time monitoring.
"""

import os
import sys
import json
import asyncio
import logging
import signal
import threading
from datetime import datetime

# ─── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Late import — aiohttp must be installed
try:
    from aiohttp import web
    import aiohttp
except ImportError:
    logger.error("aiohttp not installed. Run: pip install aiohttp")
    sys.exit(1)

from config import Config
from services.database import init_db, get_db_standalone
from services import database as db
from services.realtime_engine import RealtimeEngine

# ─── Global state ────────────────────────────────────────────────────────────
engine: RealtimeEngine = None
ws_clients: set = set()


# ═══════════════════════════════════════════════════════════════════════════════
# WebSocket handler — pushes real-time updates to all connected browsers
# ═══════════════════════════════════════════════════════════════════════════════
async def ws_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    ws_clients.add(ws)
    logger.info("WebSocket client connected (%d total)", len(ws_clients))

    # Send current snapshot immediately
    if engine and engine.latest_snapshot:
        try:
            await ws.send_json({"event": "classroom_update", "data": engine.latest_snapshot})
        except Exception:
            pass

    try:
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                # Client can send commands (future extensibility)
                pass
            elif msg.type == aiohttp.WSMsgType.ERROR:
                break
    finally:
        ws_clients.discard(ws)
        logger.info("WebSocket client disconnected (%d remain)", len(ws_clients))

    return ws


async def broadcast_to_clients(data: dict):
    """Send data to all connected WebSocket clients."""
    if not ws_clients:
        return
    payload = json.dumps({"event": "classroom_update", "data": data})
    dead = set()
    for ws in ws_clients:
        try:
            await ws.send_str(payload)
        except Exception:
            dead.add(ws)
    ws_clients -= dead


# ═══════════════════════════════════════════════════════════════════════════════
# REST API Handlers
# ═══════════════════════════════════════════════════════════════════════════════

# ── Dashboard page ────────────────────────────────────────────────────────────
async def index_handler(request):
    path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    return web.FileResponse(path)


# ── Students API ──────────────────────────────────────────────────────────────
async def list_students(request):
    students = db.get_all_students_standalone()
    return web.json_response({"students": students, "count": len(students)})


async def get_student(request):
    sid = int(request.match_info["id"])
    student = db.get_student_by_id_standalone(sid)
    if not student:
        return web.json_response({"error": "Student not found"}, status=404)
    student.pop("embedding", None)
    return web.json_response(student)


async def enroll_student(request):
    reader = await request.multipart()
    name = roll_number = ""
    photo_data = None

    async for part in reader:
        if part.name == "name":
            name = (await part.text()).strip()
        elif part.name == "roll_number":
            roll_number = (await part.text()).strip()
        elif part.name == "photo":
            photo_data = await part.read()

    if not name or not roll_number:
        return web.json_response({"error": "name and roll_number are required"}, status=400)

    # Check uniqueness
    existing = [s for s in db.get_all_students_standalone() if s["roll_number"] == roll_number]
    if existing:
        return web.json_response({"error": f"roll_number '{roll_number}' already enrolled"}, status=409)

    photo_path = None
    embedding = None
    photo_img = None

    # Save photo to temp file if provided
    if photo_data:
        import cv2
        import numpy as np
        faces_dir = Config.FACES_DIR
        os.makedirs(faces_dir, exist_ok=True)
        temp_path = os.path.join(faces_dir, f"temp_{roll_number}.jpg")
        with open(temp_path, "wb") as f:
            f.write(photo_data)
        photo_img = cv2.imread(temp_path)

    # Insert student first to get real ID
    student_id = db.insert_student_standalone(name, roll_number, photo_path)

    # Rename photo to permanent path
    if photo_data:
        try:
            faces_dir = Config.FACES_DIR
            temp_path = os.path.join(faces_dir, f"temp_{roll_number}.jpg")
            final_path = os.path.join(faces_dir, f"student_{student_id}.jpg")
            if os.path.exists(temp_path):
                os.rename(temp_path, final_path)
                photo_path = final_path
                import sqlite3
                conn = sqlite3.connect(Config.DATABASE_PATH)
                conn.execute("UPDATE students SET photo_path=? WHERE id=?", (final_path, student_id))
                conn.commit()
                conn.close()
        except Exception as e:
            logger.error("Photo rename error: %s", e)

    # Extract face embedding AFTER student insert so we have the real student_id
    if photo_img is not None and engine:
        import numpy as np
        embedding = engine.face_svc.enroll_student_from_images(student_id, [photo_img])

    # Persist embedding
    if embedding is not None:
        db.update_student_embedding_standalone(student_id, embedding)
        if engine:
            import numpy as np
            engine.face_svc._enrolled[student_id] = np.array(embedding, dtype=np.float32)

    return web.json_response({
        "student_id": student_id,
        "name": name,
        "roll_number": roll_number,
        "has_embedding": embedding is not None,
        "photo_path": photo_path,
    }, status=201)


async def add_student_photo(request):
    sid = int(request.match_info["id"])
    student = db.get_student_by_id_standalone(sid)
    if not student:
        return web.json_response({"error": "Student not found"}, status=404)

    reader = await request.multipart()
    images = []
    first_photo_data = None
    import cv2
    import numpy as np

    async for part in reader:
        if part.name == "photos":
            data = await part.read()
            if first_photo_data is None:
                first_photo_data = data
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                images.append(img)

    if not images:
        return web.json_response({"error": "Could not decode any uploaded image"}, status=422)

    if not engine:
        return web.json_response({"error": "Engine not running"}, status=500)

    embedding = engine.face_svc.enroll_student_from_images(sid, images)
    if embedding is None:
        return web.json_response({"error": "No face detected in uploaded images"}, status=422)

    db.update_student_embedding_standalone(sid, embedding)
    photo_path = None
    if first_photo_data:
        faces_dir = Config.FACES_DIR
        os.makedirs(faces_dir, exist_ok=True)
        photo_path = os.path.join(faces_dir, f"student_{sid}.jpg")
        with open(photo_path, "wb") as f:
            f.write(first_photo_data)
        with get_db_standalone() as conn:
            conn.execute("UPDATE students SET photo_path=? WHERE id=?", (photo_path, sid))

    if engine:
        engine.reload_embeddings()

    return web.json_response({
        "student_id": sid,
        "has_embedding": True,
        "samples_used": len(images),
        "photo_path": photo_path,
    })


async def delete_student(request):
    sid = int(request.match_info["id"])
    student = db.get_student_by_id_standalone(sid)
    if not student:
        return web.json_response({"error": "Student not found"}, status=404)

    if engine:
        engine.face_svc._enrolled.pop(sid, None)

    with get_db_standalone() as conn:
        conn.execute("DELETE FROM attendance_log WHERE student_id=?", (sid,))
        conn.execute("DELETE FROM students WHERE id=?", (sid,))

    return web.json_response({"deleted": sid})


# ── Attendance API ────────────────────────────────────────────────────────────
async def attendance_today(request):
    from datetime import date
    today = date.today().isoformat()
    sheet = db.get_attendance_for_date_standalone(today)
    summary = db.get_attendance_summary_standalone()
    return web.json_response({"date": today, "attendance": sheet, "summary": summary})


async def attendance_summary(request):
    summary = db.get_attendance_summary_standalone()
    return web.json_response(summary)


async def attendance_by_date(request):
    target_date = request.match_info["date"]
    sheet = db.get_attendance_for_date_standalone(target_date)
    return web.json_response({"date": target_date, "attendance": sheet, "count": len(sheet)})


async def mark_attendance(request):
    body = await request.json()
    student_id = body.get("student_id")
    confidence = float(body.get("confidence", 1.0))
    zone = body.get("zone", "A")

    if not student_id:
        return web.json_response({"error": "student_id is required"}, status=400)

    student = db.get_student_by_id_standalone(student_id)
    if not student:
        return web.json_response({"error": "Student not found"}, status=404)

    db.upsert_attendance_standalone(student_id, confidence, zone)
    from datetime import date
    return web.json_response({
        "marked": True,
        "student_id": student_id,
        "date": date.today().isoformat(),
        "zone": zone,
    })


async def recent_attendance(request):
    limit = int(request.query.get("limit", "10"))
    records = db.get_recent_attendance_standalone(min(limit, 50))
    return web.json_response({"recent": records, "count": len(records)})


async def delete_attendance(request):
    target_date = request.match_info["date"]
    sid = int(request.match_info["sid"])
    with get_db_standalone() as conn:
        conn.execute(
            "DELETE FROM attendance_log WHERE student_id=? AND session_date=?",
            (sid, target_date),
        )
    return web.json_response({"deleted": True, "student_id": sid, "date": target_date})


# ── Zone API ──────────────────────────────────────────────────────────────────
async def zone_status(request):
    if engine and engine.latest_snapshot:
        return web.json_response(engine.latest_snapshot)
    empty_zones = [
        {"zone": z, "occupancy": 0, "ac_on": False, "fan_on": False,
         "light_on": False, "student_ids": [], "status": "empty", "empty_seconds": 0}
        for z in ["A", "B", "C", "D"]
    ]
    return web.json_response({"zones": empty_zones, "total_occupancy": 0, "timestamp": None})


async def zone_bounds(request):
    if engine and engine.zone_svc:
        return web.json_response({"bounds": engine.zone_svc.get_zone_bounds()})
    return web.json_response({"bounds": [], "message": "Zone service not yet initialised"})


# ── Analytics API ─────────────────────────────────────────────────────────────
async def analytics_energy(request):
    from collections import defaultdict
    from datetime import date
    watts = {"ac": Config.WATT_AC, "fan": Config.WATT_FAN, "light": Config.WATT_LIGHT}
    snapshots = db.get_zone_snapshots_today_standalone()
    HOURS_PER_SNAPSHOT = 30 / 3600
    zone_kwh = defaultdict(float)
    for snap in snapshots:
        w = 0
        if snap["ac_on"]:    w += watts["ac"]
        if snap["fan_on"]:   w += watts["fan"]
        if snap["light_on"]: w += watts["light"]
        zone_kwh[snap["zone"]] += (w * HOURS_PER_SNAPSHOT) / 1000
    total_kwh = round(sum(zone_kwh.values()), 3)
    baseline = 4 * (watts["ac"] + watts["fan"] + watts["light"]) * 8 / 1000
    savings = round(max(baseline - total_kwh, 0), 3)
    co2_saved = round(savings * 0.46, 3)
    return web.json_response({
        "date": date.today().isoformat(),
        "total_kwh": total_kwh,
        "by_zone": {z: round(v, 3) for z, v in zone_kwh.items()},
        "savings_kwh": savings,
        "co2_saved_kg": co2_saved,
    })


async def analytics_attendance_trend(request):
    from datetime import date, timedelta
    days = min(int(request.query.get("days", "7")), 90)
    today = date.today()
    labels, present = [], []
    for i in range(days - 1, -1, -1):
        d = (today - timedelta(days=i)).isoformat()
        labels.append(d)
        with get_db_standalone() as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM attendance_log WHERE session_date=?", (d,)
            ).fetchone()[0]
        present.append(count)
    return web.json_response({"labels": labels, "present": present})


async def analytics_summary(request):
    from datetime import date
    attendance = db.get_attendance_summary_standalone()
    snapshots = db.get_zone_snapshots_today_standalone()
    current_occupancy = 0
    if engine and engine.latest_snapshot:
        current_occupancy = engine.latest_snapshot.get("total_occupancy", 0)
    watts = {"ac": Config.WATT_AC, "fan": Config.WATT_FAN, "light": Config.WATT_LIGHT}
    HOURS_PER_SNAPSHOT = 30 / 3600
    total_kwh = 0.0
    for snap in snapshots:
        w = 0
        if snap["ac_on"]:    w += watts["ac"]
        if snap["fan_on"]:   w += watts["fan"]
        if snap["light_on"]: w += watts["light"]
        total_kwh += (w * HOURS_PER_SNAPSHOT) / 1000
    return web.json_response({
        "date": date.today().isoformat(),
        "attendance": attendance,
        "current_occupancy": current_occupancy,
        "energy_kwh_today": round(total_kwh, 3),
        "zones_occupied": sum(1 for s in snapshots[-4:] if s["occupancy"] > 0) if snapshots else 0,
    })


# ── Appliance API ─────────────────────────────────────────────────────────────
async def appliance_status(request):
    result = {}
    for zone in ["A", "B", "C", "D"]:
        auto_state = {"ac_on": False, "fan_on": False, "light_on": False}
        if engine and engine.zone_svc:
            s = engine.zone_svc.states.get(zone)
            if s:
                auto_state = {"ac_on": s.ac_on, "fan_on": s.fan_on, "light_on": s.light_on}
        override = db.get_active_override_standalone(zone)
        if override:
            merged = {**auto_state}
            if override["ac_on"] is not None:    merged["ac_on"] = bool(override["ac_on"])
            if override["fan_on"] is not None:   merged["fan_on"] = bool(override["fan_on"])
            if override["light_on"] is not None: merged["light_on"] = bool(override["light_on"])
            merged["source"] = "override"
            result[zone] = merged
        else:
            auto_state["source"] = "auto"
            result[zone] = auto_state
    return web.json_response({"zones": result})


async def set_appliance_override(request):
    body = await request.json()
    zone = str(body.get("zone", "")).upper()
    if zone not in {"A", "B", "C", "D"}:
        return web.json_response({"error": "zone must be A, B, C, or D"}, status=400)
    def to_int(v):
        return int(bool(v)) if v is not None else None
    db.insert_override_standalone(
        zone, to_int(body.get("ac_on")), to_int(body.get("fan_on")),
        to_int(body.get("light_on")), str(body.get("set_by", "user"))
    )
    return web.json_response({"override_set": True, "zone": zone})


async def clear_appliance_override(request):
    body = await request.json()
    zone = str(body.get("zone", "")).upper()
    if zone not in {"A", "B", "C", "D"}:
        return web.json_response({"error": "zone must be A, B, C, or D"}, status=400)
    with get_db_standalone() as conn:
        conn.execute(
            "UPDATE appliance_overrides SET expires_at=datetime('now') "
            "WHERE zone=? AND (expires_at IS NULL OR expires_at > datetime('now'))",
            (zone,),
        )
    return web.json_response({"cleared": True, "zone": zone})


# ── Camera Control API ────────────────────────────────────────────────────────
async def set_camera_pause(request):
    body = await request.json()
    pause = body.get("pause", False)
    if engine:
        engine.pause_detection = bool(pause)
        return web.json_response({"paused": engine.pause_detection})
    return web.json_response({"error": "Engine not running"}, status=500)


async def latest_camera_frame(request):
    if not engine:
        return web.json_response({"error": "Engine not running"}, status=503)
    frame = engine.get_latest_jpeg()
    if not frame:
        return web.json_response({"error": "Camera frame not ready"}, status=503)
    return web.Response(
        body=frame,
        content_type="image/jpeg",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


async def camera_stream(request):
    if not engine:
        return web.json_response({"error": "Engine not running"}, status=503)

    response = web.StreamResponse(
        status=200,
        reason="OK",
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Connection": "close",
        },
    )
    await response.prepare(request)

    try:
        while True:
            frame = engine.get_latest_jpeg()
            if frame:
                await response.write(
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
                    + frame
                    + b"\r\n"
                )
            await asyncio.sleep(0.03)
    except (asyncio.CancelledError, ConnectionResetError, RuntimeError):
        pass
    finally:
        try:
            await response.write_eof()
        except Exception:
            pass

    return response


# ── Face detection API (for manual snap) ──────────────────────────────────────
async def detect_faces(request):
    reader = await request.multipart()
    frame_data = None
    async for part in reader:
        if part.name == "frame":
            frame_data = await part.read()

    if not frame_data:
        return web.json_response({"error": "No frame provided"}, status=400)

    import cv2
    import numpy as np
    from services.face_service import cosine_similarity

    arr = np.frombuffer(frame_data, dtype=np.uint8)
    bgr_frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr_frame is None:
        return web.json_response({"error": "Invalid image data"}, status=400)

    if not engine:
        return web.json_response({"matches": [], "timestamp": None})

    face_svc = engine.face_svc
    faces = face_svc.get_faces_from_frame(bgr_frame)
    if not faces or not face_svc._enrolled:
        return web.json_response({"matches": [], "timestamp": None})

    matches = []
    threshold = face_svc.threshold
    for face_data in faces:
        face_embedding = face_data.get("embedding")
        if face_embedding is None:
            continue
        best_match, best_confidence = None, 0
        for student_id, enrolled_emb in face_svc._enrolled.items():
            sim = cosine_similarity(face_embedding, enrolled_emb)
            if sim > best_confidence:
                best_confidence = sim
                best_match = student_id
        if best_match and best_confidence > threshold:
            student = db.get_student_by_id_standalone(best_match)
            if student:
                db.upsert_attendance_standalone(best_match, float(best_confidence), "A")
                matches.append({
                    "student_id": best_match,
                    "student_name": student["name"],
                    "roll_number": student["roll_number"],
                    "confidence": round(float(best_confidence), 4),
                    "marked": True,
                })

    return web.json_response({
        "matches": matches,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    })


# ═══════════════════════════════════════════════════════════════════════════════
# Application factory
# ═══════════════════════════════════════════════════════════════════════════════
def create_app():
    app = web.Application()

    # ── CORS middleware ───────────────────────────────────────────────────────
    @web.middleware
    async def cors_middleware(request, handler):
        if request.method == "OPTIONS":
            resp = web.Response()
        else:
            try:
                resp = await handler(request)
            except web.HTTPException as e:
                resp = e
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return resp

    app.middlewares.append(cors_middleware)

    # ── Routes ────────────────────────────────────────────────────────────────
    app.router.add_get("/", index_handler)
    app.router.add_get("/ws", ws_handler)

    # Students
    app.router.add_get("/api/students/", list_students)
    app.router.add_get("/api/students/{id}", get_student)
    app.router.add_post("/api/students/enroll", enroll_student)
    app.router.add_post("/api/students/{id}/photo", add_student_photo)
    app.router.add_delete("/api/students/{id}", delete_student)

    # Attendance
    app.router.add_get("/api/attendance/today", attendance_today)
    app.router.add_get("/api/attendance/summary", attendance_summary)
    app.router.add_get("/api/attendance/recent", recent_attendance)
    app.router.add_get("/api/attendance/{date}", attendance_by_date)
    app.router.add_post("/api/attendance/", mark_attendance)
    app.router.add_post("/api/attendance/mark", mark_attendance)
    app.router.add_delete("/api/attendance/{date}/{sid}", delete_attendance)

    # Zones
    app.router.add_get("/api/zones/status", zone_status)
    app.router.add_get("/api/zones/bounds", zone_bounds)
    app.router.add_get("/api/zones/snapshot", zone_status)

    # Analytics
    app.router.add_get("/api/analytics/energy", analytics_energy)
    app.router.add_get("/api/analytics/attendance/trend", analytics_attendance_trend)
    app.router.add_get("/api/analytics/summary", analytics_summary)

    # Appliances
    app.router.add_get("/api/appliances/status", appliance_status)
    app.router.add_post("/api/appliances/override", set_appliance_override)
    app.router.add_post("/api/appliances/override/clear", clear_appliance_override)

    # Detection & Camera Control
    app.router.add_post("/api/camera/pause", set_camera_pause)
    app.router.add_get("/api/camera/latest.jpg", latest_camera_frame)
    app.router.add_get("/api/camera/stream", camera_stream)
    app.router.add_post("/api/detect/faces", detect_faces)

    # Static files
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    if os.path.isdir(static_dir):
        app.router.add_static("/static/", static_dir)

    return app


# ═══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════════
async def start_engine(app):
    """Start the realtime camera engine as a background task."""
    global engine
    loop = asyncio.get_event_loop()
    engine = RealtimeEngine(Config, broadcast_callback=broadcast_to_clients, loop=loop)
    engine.start()
    logger.info("🚀 Realtime engine started — auto-attendance is ACTIVE")


async def stop_engine(app):
    """Gracefully stop the engine."""
    global engine
    if engine:
        engine.stop()
        logger.info("Realtime engine stopped")


def main():
    # Init database
    init_db_standalone()
    logger.info("Database initialised")

    app = create_app()
    app.on_startup.append(start_engine)
    app.on_cleanup.append(stop_engine)

    port = int(os.getenv("PORT", "5000"))
    logger.info("═" * 60)
    logger.info("  ClassroomAI — Real-Time Attendance System")
    logger.info("  Open http://localhost:%d in your browser", port)
    logger.info("  No Flask dependency — pure asyncio + aiohttp")
    logger.info("═" * 60)

    web.run_app(app, host="0.0.0.0", port=port, print=None)


def init_db_standalone():
    """Initialise DB without Flask context."""
    import sqlite3
    path = Config.DATABASE_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    from services.database import SCHEMA
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()
    logger.info("Schema applied to %s", path)


if __name__ == "__main__":
    main()

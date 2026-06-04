"""
Database service — SQLite via Python's built-in sqlite3.
All schema creation and reusable query helpers live here.

Provides BOTH Flask-context and standalone versions of every function.
The standalone versions (suffix _standalone) work without Flask and
read DATABASE_PATH directly from config.
"""

import sqlite3
import json
import logging
from contextlib import contextmanager
from datetime import date, datetime

logger = logging.getLogger(__name__)

# Import config for standalone path
from config import Config

# ─── Connection helpers ───────────────────────────────────────────────────────

@contextmanager
def get_db_standalone():
    """Yield a thread-safe sqlite3 connection without Flask context."""
    path = Config.DATABASE_PATH
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# Legacy Flask-aware helper (kept for backwards compat if needed)
@contextmanager
def get_db():
    """Yield a sqlite3 connection — tries Flask context, falls back to standalone."""
    try:
        from flask import current_app
        path = current_app.config["DATABASE_PATH"]
    except (ImportError, RuntimeError):
        path = Config.DATABASE_PATH
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ─── Schema ───────────────────────────────────────────────────────────────────
SCHEMA = """
-- Students enrolled in the system
CREATE TABLE IF NOT EXISTS students (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT    NOT NULL,
    roll_number   TEXT    NOT NULL UNIQUE,
    embedding     TEXT,           -- JSON array of 512 floats (ArcFace vector)
    photo_path    TEXT,           -- path to enrollment photo
    enrolled_at   TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- Zone occupancy snapshots (time-series)
CREATE TABLE IF NOT EXISTS zone_snapshots (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at   TEXT    NOT NULL DEFAULT (datetime('now')),
    zone          TEXT    NOT NULL CHECK(zone IN ('A','B','C','D')),
    occupancy     INTEGER NOT NULL DEFAULT 0,
    ac_on         INTEGER NOT NULL DEFAULT 0,
    fan_on        INTEGER NOT NULL DEFAULT 0,
    light_on      INTEGER NOT NULL DEFAULT 0
);

-- Daily attendance log
CREATE TABLE IF NOT EXISTS attendance_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id      INTEGER NOT NULL REFERENCES students(id),
    session_date    TEXT    NOT NULL,   -- ISO date  YYYY-MM-DD
    first_seen_at   TEXT    NOT NULL,   -- ISO datetime
    last_seen_at    TEXT,               -- updated on re-detection
    confidence      REAL    NOT NULL,
    zone            TEXT    NOT NULL,
    UNIQUE(student_id, session_date)    -- one record per student per day
);

-- Appliance override log
CREATE TABLE IF NOT EXISTS appliance_overrides (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    zone        TEXT    NOT NULL,
    ac_on       INTEGER,   -- NULL = not overridden
    fan_on      INTEGER,
    light_on    INTEGER,
    set_by      TEXT    NOT NULL DEFAULT 'system',
    set_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    expires_at  TEXT                         -- NULL = permanent until next auto-cycle
);

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance_log(session_date);
CREATE INDEX IF NOT EXISTS idx_snapshots_time  ON zone_snapshots(recorded_at);
"""


def init_db():
    """Create all tables — requires Flask context."""
    try:
        from flask import current_app
        path = current_app.config["DATABASE_PATH"]
    except (ImportError, RuntimeError):
        path = Config.DATABASE_PATH
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()
    logger.info("Schema applied to %s", path)


def init_db_standalone():
    """Create all tables without Flask context."""
    import os
    path = Config.DATABASE_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()
    logger.info("Schema applied to %s", path)


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE functions (no Flask dependency)
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Student helpers ──────────────────────────────────────────────────────────
def insert_student_standalone(name: str, roll_number: str, photo_path: str = None) -> int:
    with get_db_standalone() as conn:
        cur = conn.execute(
            "INSERT INTO students (name, roll_number, photo_path) VALUES (?,?,?)",
            (name, roll_number, photo_path),
        )
        return cur.lastrowid


def update_student_embedding_standalone(student_id: int, embedding: list):
    with get_db_standalone() as conn:
        conn.execute(
            "UPDATE students SET embedding=? WHERE id=?",
            (json.dumps(embedding), student_id),
        )


def get_all_students_standalone() -> list[dict]:
    with get_db_standalone() as conn:
        rows = conn.execute(
            "SELECT id, name, roll_number, photo_path, enrolled_at, "
            "(embedding IS NOT NULL) AS has_embedding FROM students ORDER BY name"
        ).fetchall()
        return [dict(r) for r in rows]


def get_student_by_id_standalone(student_id: int) -> dict | None:
    with get_db_standalone() as conn:
        row = conn.execute("SELECT * FROM students WHERE id=?", (student_id,)).fetchone()
        return dict(row) if row else None


def get_students_with_embeddings_standalone() -> list[dict]:
    with get_db_standalone() as conn:
        rows = conn.execute(
            "SELECT id, name, roll_number, photo_path, embedding FROM students "
            "WHERE embedding IS NOT NULL"
        ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["embedding"] = json.loads(d["embedding"])
            result.append(d)
        return result


# ─── Attendance helpers ───────────────────────────────────────────────────────
def upsert_attendance_standalone(student_id: int, confidence: float, zone: str):
    today = date.today().isoformat()
    now = datetime.now().isoformat(timespec="seconds")
    with get_db_standalone() as conn:
        existing = conn.execute(
            "SELECT id FROM attendance_log WHERE student_id=? AND session_date=?",
            (student_id, today),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE attendance_log SET last_seen_at=?, confidence=MAX(confidence,?), zone=? "
                "WHERE student_id=? AND session_date=?",
                (now, confidence, zone, student_id, today),
            )
        else:
            conn.execute(
                "INSERT INTO attendance_log "
                "(student_id, session_date, first_seen_at, last_seen_at, confidence, zone) "
                "VALUES (?,?,?,?,?,?)",
                (student_id, today, now, now, confidence, zone),
            )


def get_attendance_for_date_standalone(target_date: str = None) -> list[dict]:
    target_date = target_date or date.today().isoformat()
    with get_db_standalone() as conn:
        rows = conn.execute(
            """
            SELECT
                s.id          AS student_id,
                s.name,
                s.roll_number,
                CASE WHEN a.id IS NOT NULL THEN 'Present' ELSE 'Absent' END AS status,
                a.first_seen_at,
                a.last_seen_at,
                a.confidence,
                a.zone
            FROM students s
            LEFT JOIN attendance_log a
                ON a.student_id = s.id AND a.session_date = ?
            ORDER BY s.name
            """,
            (target_date,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_attendance_summary_standalone() -> dict:
    today = date.today().isoformat()
    with get_db_standalone() as conn:
        total = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        present = conn.execute(
            "SELECT COUNT(*) FROM attendance_log WHERE session_date=?", (today,)
        ).fetchone()[0]
        return {"date": today, "total": total, "present": present, "absent": total - present}


def get_all_attendance_records_standalone(limit: int = 100, offset: int = 0) -> list[dict]:
    with get_db_standalone() as conn:
        rows = conn.execute(
            """
            SELECT
                a.id, s.id AS student_id, s.name, s.roll_number,
                a.session_date, a.first_seen_at, a.last_seen_at,
                a.confidence, a.zone
            FROM attendance_log a
            JOIN students s ON a.student_id = s.id
            ORDER BY a.first_seen_at DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
        return [dict(r) for r in rows]


def get_recent_attendance_standalone(limit: int = 10) -> list[dict]:
    with get_db_standalone() as conn:
        rows = conn.execute(
            """
            SELECT
                a.id, s.id AS student_id, s.name, s.roll_number,
                a.session_date, a.first_seen_at, a.confidence, a.zone
            FROM attendance_log a
            JOIN students s ON a.student_id = s.id
            ORDER BY a.first_seen_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


# ─── Zone snapshot helpers ────────────────────────────────────────────────────
def insert_zone_snapshot_standalone(zone: str, occupancy: int,
                                    ac_on: bool, fan_on: bool, light_on: bool):
    with get_db_standalone() as conn:
        conn.execute(
            "INSERT INTO zone_snapshots (zone, occupancy, ac_on, fan_on, light_on) "
            "VALUES (?,?,?,?,?)",
            (zone, occupancy, int(ac_on), int(fan_on), int(light_on)),
        )


def get_zone_snapshots_today_standalone() -> list[dict]:
    with get_db_standalone() as conn:
        rows = conn.execute(
            "SELECT * FROM zone_snapshots "
            "WHERE date(recorded_at) = date('now') ORDER BY recorded_at"
        ).fetchall()
        return [dict(r) for r in rows]


# ─── Appliance override helpers ───────────────────────────────────────────────
def insert_override_standalone(zone: str, ac_on: int | None, fan_on: int | None,
                               light_on: int | None, set_by: str = "user"):
    with get_db_standalone() as conn:
        conn.execute(
            "INSERT INTO appliance_overrides (zone, ac_on, fan_on, light_on, set_by) "
            "VALUES (?,?,?,?,?)",
            (zone, ac_on, fan_on, light_on, set_by),
        )


def get_active_override_standalone(zone: str) -> dict | None:
    with get_db_standalone() as conn:
        row = conn.execute(
            "SELECT * FROM appliance_overrides "
            "WHERE zone=? AND (expires_at IS NULL OR expires_at > datetime('now')) "
            "ORDER BY set_at DESC LIMIT 1",
            (zone,),
        ).fetchone()
        return dict(row) if row else None


# ═══════════════════════════════════════════════════════════════════════════════
# LEGACY Flask-context functions (kept for backwards compatibility)
# ═══════════════════════════════════════════════════════════════════════════════

def insert_student(name: str, roll_number: str, photo_path: str = None) -> int:
    return insert_student_standalone(name, roll_number, photo_path)

def update_student_embedding(student_id: int, embedding: list):
    update_student_embedding_standalone(student_id, embedding)

def get_all_students() -> list[dict]:
    return get_all_students_standalone()

def get_student_by_id(student_id: int) -> dict | None:
    return get_student_by_id_standalone(student_id)

def get_students_with_embeddings() -> list[dict]:
    return get_students_with_embeddings_standalone()

def upsert_attendance(student_id: int, confidence: float, zone: str):
    upsert_attendance_standalone(student_id, confidence, zone)

def get_attendance_for_date(target_date: str = None) -> list[dict]:
    return get_attendance_for_date_standalone(target_date)

def get_attendance_summary() -> dict:
    return get_attendance_summary_standalone()

def get_all_attendance_records(limit: int = 100, offset: int = 0) -> list[dict]:
    return get_all_attendance_records_standalone(limit, offset)

def get_recent_attendance(limit: int = 10) -> list[dict]:
    return get_recent_attendance_standalone(limit)

def insert_zone_snapshot(zone: str, occupancy: int, ac_on: bool, fan_on: bool, light_on: bool):
    insert_zone_snapshot_standalone(zone, occupancy, ac_on, fan_on, light_on)

def get_zone_snapshots_today() -> list[dict]:
    return get_zone_snapshots_today_standalone()

def insert_override(zone: str, ac_on, fan_on, light_on, set_by: str = "user"):
    insert_override_standalone(zone, ac_on, fan_on, light_on, set_by)

def get_active_override(zone: str) -> dict | None:
    return get_active_override_standalone(zone)

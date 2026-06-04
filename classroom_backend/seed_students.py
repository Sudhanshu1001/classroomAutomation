"""
seed_students.py
================
Inserts 10 mock students into the database and generates synthetic
ArcFace embeddings so the full attendance pipeline works without real camera input.

Run once:
    python seed_students.py

For production enrollment, use:
    POST /api/students/enroll  with a real photo
"""

import os
import sys
import json
import sqlite3
import numpy as np

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config

DB_PATH = Config.DATABASE_PATH

STUDENTS = [
    {"name": "Aarav Sharma",    "roll_number": "CS2024001"},
    {"name": "Priya Patel",     "roll_number": "CS2024002"},
    {"name": "Rohan Verma",     "roll_number": "CS2024003"},
    {"name": "Anjali Singh",    "roll_number": "CS2024004"},
    {"name": "Vikram Nair",     "roll_number": "CS2024005"},
    {"name": "Sneha Gupta",     "roll_number": "CS2024006"},
    {"name": "Arjun Mehta",     "roll_number": "CS2024007"},
    {"name": "Kavya Reddy",     "roll_number": "CS2024008"},
    {"name": "Siddharth Kumar", "roll_number": "CS2024009"},
    {"name": "Nisha Iyer",      "roll_number": "CS2024010"},
]


def _random_unit_embedding(dim: int = 512) -> list[float]:
    """Generate a random L2-normalised vector (stand-in for ArcFace embedding)."""
    v = np.random.randn(dim).astype(np.float32)
    v /= np.linalg.norm(v)
    return v.tolist()


def seed():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    # Apply schema (safe even if tables exist)
    from app import create_app
    from services.database import init_db
    app = create_app()
    with app.app_context():
        init_db()

    inserted = 0
    skipped  = 0
    for s in STUDENTS:
        existing = conn.execute(
            "SELECT id FROM students WHERE roll_number=?", (s["roll_number"],)
        ).fetchone()

        if existing:
            print(f"  SKIP  {s['roll_number']}  {s['name']} (already exists)")
            skipped += 1
            continue

        embedding = _random_unit_embedding()
        cur = conn.execute(
            "INSERT INTO students (name, roll_number, embedding) VALUES (?,?,?)",
            (s["name"], s["roll_number"], json.dumps(embedding)),
        )
        print(f"  INSERT id={cur.lastrowid:>2}  {s['roll_number']}  {s['name']}")
        inserted += 1

    conn.commit()
    conn.close()
    print(f"\nDone — {inserted} inserted, {skipped} skipped.")
    print(f"Database: {DB_PATH}")


if __name__ == "__main__":
    seed()
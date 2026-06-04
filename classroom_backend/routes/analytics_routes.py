"""
Analytics Routes  —  /api/analytics
======================================
GET /api/analytics/energy          — estimated energy usage today
GET /api/analytics/occupancy       — hourly occupancy chart data (today)
GET /api/analytics/attendance/trend — daily attendance count for last N days
GET /api/analytics/summary         — dashboard summary card
"""

from __future__ import annotations
import logging
from collections import defaultdict
from datetime import date, timedelta

from flask import Blueprint, jsonify, request, current_app

from services import database as db

logger = logging.getLogger(__name__)
analytics_bp = Blueprint("analytics", __name__)


def _watt_config():
    cfg = current_app.config
    return {
        "ac":    cfg.get("WATT_AC",    1500),
        "fan":   cfg.get("WATT_FAN",   75),
        "light": cfg.get("WATT_LIGHT", 40),
    }


# ── GET /api/analytics/energy ─────────────────────────────────────────────────
@analytics_bp.get("/energy")
def energy_usage():
    """
    Estimates kWh consumed today per zone and in total.
    Based on zone snapshot counts where appliances were ON.

    Response:
    {
        "date": "2024-08-01",
        "total_kwh": 4.32,
        "by_zone": { "A": 1.2, "B": 0.9, "C": 0.8, "D": 1.42 },
        "savings_kwh": 2.1,     (vs. always-on baseline)
        "co2_saved_kg": 0.97
    }
    """
    watts = _watt_config()
    snapshots = db.get_zone_snapshots_today()

    # Each snapshot represents ~30 s of state → 30/3600 hours
    HOURS_PER_SNAPSHOT = 30 / 3600

    zone_kwh: dict[str, float] = defaultdict(float)
    for snap in snapshots:
        w = 0
        if snap["ac_on"]:    w += watts["ac"]
        if snap["fan_on"]:   w += watts["fan"]
        if snap["light_on"]: w += watts["light"]
        kwh = (w * HOURS_PER_SNAPSHOT) / 1000
        zone_kwh[snap["zone"]] += kwh

    total_kwh   = round(sum(zone_kwh.values()), 3)
    # Baseline: if all 4 zones ran all the appliances for 8 h
    baseline    = 4 * (watts["ac"] + watts["fan"] + watts["light"]) * 8 / 1000
    savings     = round(max(baseline - total_kwh, 0), 3)
    # CO₂ factor: ~0.46 kg CO₂/kWh (India grid average)
    co2_saved   = round(savings * 0.46, 3)

    return jsonify({
        "date":         date.today().isoformat(),
        "total_kwh":    total_kwh,
        "by_zone":      {z: round(v, 3) for z, v in zone_kwh.items()},
        "savings_kwh":  savings,
        "co2_saved_kg": co2_saved,
    }), 200


# ── GET /api/analytics/occupancy ─────────────────────────────────────────────
@analytics_bp.get("/occupancy")
def occupancy_trend():
    """
    Hourly average occupancy for today, broken down by zone.
    Useful for a bar/line chart on the dashboard.

    Response:
    {
        "labels": ["08:00", "09:00", ...],
        "datasets": {
            "A": [0, 3, 5, 4, ...],
            "B": [0, 2, 3, 3, ...],
            ...
        }
    }
    """
    snapshots = db.get_zone_snapshots_today()

    # Bucket by hour
    hourly: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for snap in snapshots:
        hour = snap["recorded_at"][11:13] + ":00"
        hourly[hour][snap["zone"]].append(snap["occupancy"])

    all_hours = sorted(hourly.keys())
    zones = ["A", "B", "C", "D"]
    datasets = {
        z: [
            round(sum(hourly[h].get(z, [0])) / max(len(hourly[h].get(z, [0])), 1), 1)
            for h in all_hours
        ]
        for z in zones
    }

    return jsonify({"labels": all_hours, "datasets": datasets}), 200


# ── GET /api/analytics/attendance/trend ───────────────────────────────────────
@analytics_bp.get("/attendance/trend")
def attendance_trend():
    """
    Daily present count for the last N days (default 7).

    Query param: ?days=14

    Response:
    {
        "labels": ["2024-07-26", ..., "2024-08-01"],
        "present": [8, 7, 9, 10, 6, 8, 9]
    }
    """
    days = min(int(request.args.get("days", 7)), 90)
    today = date.today()

    labels  = []
    present = []

    from services.database import get_db
    for i in range(days - 1, -1, -1):
        d = (today - timedelta(days=i)).isoformat()
        labels.append(d)
        with get_db() as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM attendance_log WHERE session_date=?", (d,)
            ).fetchone()[0]
        present.append(count)

    return jsonify({"labels": labels, "present": present}), 200


# ── GET /api/analytics/summary ────────────────────────────────────────────────
@analytics_bp.get("/summary")
def dashboard_summary():
    """
    Single endpoint that aggregates all key metrics for the dashboard summary card.
    """
    attendance = db.get_attendance_summary()
    snapshots  = db.get_zone_snapshots_today()

    cam = current_app.extensions.get("camera_service")
    current_occupancy = 0
    if cam and cam.latest_snapshot:
        current_occupancy = cam.latest_snapshot.get("total_occupancy", 0)

    # Quick energy estimate
    watts = _watt_config()
    HOURS_PER_SNAPSHOT = 30 / 3600
    total_kwh = 0.0
    for snap in snapshots:
        w = 0
        if snap["ac_on"]:    w += watts["ac"]
        if snap["fan_on"]:   w += watts["fan"]
        if snap["light_on"]: w += watts["light"]
        total_kwh += (w * HOURS_PER_SNAPSHOT) / 1000

    return jsonify({
        "date":               date.today().isoformat(),
        "attendance":         attendance,
        "current_occupancy":  current_occupancy,
        "energy_kwh_today":   round(total_kwh, 3),
        "zones_occupied":     sum(
            1 for snap in snapshots[-4:]
            if snap["occupancy"] > 0
        ) if snapshots else 0,
    }), 200
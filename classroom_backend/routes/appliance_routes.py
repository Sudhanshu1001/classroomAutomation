"""
Appliance Routes  —  /api/appliances
======================================
GET  /api/appliances/status           — current ON/OFF state for all zones
POST /api/appliances/override         — manually override a zone's appliances
POST /api/appliances/override/clear   — clear manual override (return to auto)
"""

from flask import Blueprint, jsonify, request, current_app
from services import database as db

appliance_bp = Blueprint("appliances", __name__)

VALID_ZONES = {"A", "B", "C", "D"}


@appliance_bp.get("/status")
def appliance_status():
    """
    Returns the current appliance state for all zones.
    Merges auto-controlled state with any active manual overrides.

    Response:
    {
        "zones": {
            "A": { "ac_on": true, "fan_on": true, "light_on": true, "source": "auto" },
            "B": { "ac_on": false, "fan_on": false, "light_on": false, "source": "override" },
            ...
        }
    }
    """
    cam = current_app.extensions.get("camera_service")
    result = {}

    for zone in VALID_ZONES:
        # Start with auto state from camera service
        auto_state = {"ac_on": False, "fan_on": False, "light_on": False}
        if cam and cam.zone_svc:
            s = cam.zone_svc.states.get(zone)
            if s:
                auto_state = {"ac_on": s.ac_on, "fan_on": s.fan_on, "light_on": s.light_on}

        # Check for active manual override
        override = db.get_active_override(zone)
        if override:
            merged = {**auto_state}
            if override["ac_on"]    is not None: merged["ac_on"]    = bool(override["ac_on"])
            if override["fan_on"]   is not None: merged["fan_on"]   = bool(override["fan_on"])
            if override["light_on"] is not None: merged["light_on"] = bool(override["light_on"])
            merged["source"] = "override"
            result[zone] = merged
        else:
            auto_state["source"] = "auto"
            result[zone] = auto_state

    return jsonify({"zones": result}), 200


@appliance_bp.post("/override")
def set_override():
    """
    Manually override appliance state for a zone.

    JSON body:
    {
        "zone": "B",
        "ac_on": true,
        "fan_on": false,
        "light_on": true,
        "set_by": "admin"
    }
    Omit a key to leave that appliance in auto-mode.
    """
    body = request.get_json(silent=True) or {}
    zone = str(body.get("zone", "")).upper()

    if zone not in VALID_ZONES:
        return jsonify({"error": f"zone must be one of {sorted(VALID_ZONES)}"}), 400

    ac_on    = body.get("ac_on")
    fan_on   = body.get("fan_on")
    light_on = body.get("light_on")
    set_by   = str(body.get("set_by", "user"))

    # Convert to int | None for DB
    def to_int(v):
        return int(bool(v)) if v is not None else None

    db.insert_override(zone, to_int(ac_on), to_int(fan_on), to_int(light_on), set_by)

    return jsonify({
        "override_set": True,
        "zone": zone,
        "ac_on": ac_on,
        "fan_on": fan_on,
        "light_on": light_on,
    }), 200


@appliance_bp.post("/override/clear")
def clear_override():
    """
    Expire all active overrides for a zone (returns it to auto-control).

    JSON body: { "zone": "B" }
    """
    body = request.get_json(silent=True) or {}
    zone = str(body.get("zone", "")).upper()

    if zone not in VALID_ZONES:
        return jsonify({"error": f"zone must be one of {sorted(VALID_ZONES)}"}), 400

    from services.database import get_db
    with get_db() as conn:
        conn.execute(
            "UPDATE appliance_overrides SET expires_at=datetime('now') "
            "WHERE zone=? AND (expires_at IS NULL OR expires_at > datetime('now'))",
            (zone,),
        )

    return jsonify({"cleared": True, "zone": zone}), 200
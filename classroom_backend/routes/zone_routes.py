"""
Zone Routes  —  /api/zones
==========================
GET  /api/zones/status       — live occupancy for all 4 zones
GET  /api/zones/bounds       — pixel coordinates of zone boundaries
GET  /api/zones/snapshot     — same as status (alias)
"""

from flask import Blueprint, jsonify, current_app

zone_bp = Blueprint("zones", __name__)


def _get_camera_service():
    """Retrieve the running CameraService from the app extension registry."""
    return current_app.extensions.get("camera_service")


@zone_bp.get("/status")
def zone_status():
    """
    Returns real-time occupancy and appliance state for each zone.

    Response:
    {
        "zones": [
            {
                "zone": "A",
                "occupancy": 3,
                "ac_on": true,
                "fan_on": true,
                "light_on": true,
                "student_ids": [1, 4],
                "status": "occupied",
                "empty_seconds": 0
            }, ...
        ],
        "total_occupancy": 7,
        "timestamp": "2024-01-01T08:00:00Z"
    }
    """
    cam = _get_camera_service()
    if cam and cam.latest_snapshot:
        return jsonify(cam.latest_snapshot), 200

    # Fallback: return empty state if camera hasn't started yet
    empty_zones = [
        {
            "zone": z, "occupancy": 0,
            "ac_on": False, "fan_on": False, "light_on": False,
            "student_ids": [], "status": "empty", "empty_seconds": 0,
        }
        for z in ["A", "B", "C", "D"]
    ]
    return jsonify({"zones": empty_zones, "total_occupancy": 0, "timestamp": None}), 200


@zone_bp.get("/bounds")
def zone_bounds():
    """
    Returns pixel-space bounding boxes for the 4 zones.
    Useful for overlaying zone outlines on the camera feed in the UI.

    Response:
    {
        "bounds": [
            {"zone": "A", "x1": 0, "y1": 0, "x2": 960, "y2": 540},
            ...
        ]
    }
    """
    cam = _get_camera_service()
    if cam and cam.zone_svc:
        return jsonify({"bounds": cam.zone_svc.get_zone_bounds()}), 200
    return jsonify({"bounds": [], "message": "Zone service not yet initialised"}), 202


@zone_bp.get("/snapshot")
def zone_snapshot():
    return zone_status()
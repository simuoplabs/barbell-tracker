"""
data/exporter.py
Export lift sessions to CSV and JSON for external analysis.
"""

import csv
import json
import os
from datetime import datetime
from tracker.barbell_tracker import LiftSession


def _session_to_rows(session: LiftSession) -> list[dict]:
    rows = []
    for i, pt in enumerate(session.points):
        rows.append({
            "frame": i,
            "timestamp": round(pt.timestamp, 4),
            "x_px": round(pt.x, 2),
            "y_px": round(pt.y, 2),
            "velocity_px_s": round(pt.velocity, 3),
        })
    return rows


def export_csv(session: LiftSession, out_dir: str = "exports") -> str:
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.fromtimestamp(session.start_time).strftime("%Y%m%d_%H%M%S")
    filename = f"{out_dir}/{session.athlete_id}_{session.lift_type}_{ts}.csv"

    rows = _session_to_rows(session)
    if not rows:
        return ""

    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    return filename


def export_json(session: LiftSession, out_dir: str = "exports") -> str:
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.fromtimestamp(session.start_time).strftime("%Y%m%d_%H%M%S")
    filename = f"{out_dir}/{session.athlete_id}_{session.lift_type}_{ts}.json"

    payload = {
        "athlete_id": session.athlete_id,
        "lift_type": session.lift_type,
        "start_time": session.start_time,
        "end_time": session.end_time,
        "duration_s": round(session.duration(), 3),
        "peak_velocity_px_s": round(session.peak_velocity(), 3),
        "path_deviation_px": round(session.path_deviation(), 1),
        "total_points": len(session.points),
        "path": _session_to_rows(session),
    }

    with open(filename, "w") as f:
        json.dump(payload, f, indent=2)

    return filename


def compare_sessions(sessions: list[LiftSession]) -> dict:
    """Return a comparison dict for side-by-side display."""
    results = []
    for s in sessions:
        results.append({
            "label": f"{s.lift_type} – {datetime.fromtimestamp(s.start_time).strftime('%H:%M:%S')}",
            "athlete": s.athlete_id,
            "duration_s": round(s.duration(), 2),
            "peak_velocity": round(s.peak_velocity(), 2),
            "path_deviation_px": round(s.path_deviation(), 1),
            "points": [(p.x, p.y) for p in s.points],
            "velocities": [p.velocity for p in s.points],
            "timestamps": [p.timestamp - s.start_time for p in s.points],
        })
    return results

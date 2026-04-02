"""
server.py - Barbell Path Tracker Web Server
FastAPI + WebSocket backend. The phone sends camera frames,
we run OpenCV tracking, and stream annotated frames + data back.
"""

import asyncio
import base64
import json
import os
import time
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, Response

from tracker.barbell_tracker import BarbellTracker
from data.athlete_manager import AthleteManager
from data.exporter import export_csv, export_json

app = FastAPI(title="Barbell Path Tracker")

# Mount static files (the frontend)
app.mount("/static", StaticFiles(directory="static"), name="static")

# One tracker + athlete manager per connected session
sessions: dict[str, dict] = {}


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "time": time.time()}

@app.get("/marker/{marker_id}")
async def get_marker(marker_id: int = 0):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_size = 400
    img = np.zeros((marker_size, marker_size), dtype=np.uint8)
    img = cv2.aruco.generateImageMarker(dictionary, marker_id % 50, marker_size, img, 1)
    border = 40
    bordered = np.ones((marker_size + border*2, marker_size + border*2), dtype=np.uint8) * 255
    bordered[border:border+marker_size, border:border+marker_size] = img
    _, buf = cv2.imencode(".png", bordered)
    return Response(content=buf.tobytes(), media_type="image/png")


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await websocket.accept()

    # Create per-connection tracker state
    tracker = BarbellTracker()
    athlete_mgr = AthleteManager()
    session_data = {
        "tracker": tracker,
        "athlete_mgr": athlete_mgr,
        "lift_type": "Squat",
        "athlete_id": "athlete_1",
        "frame_count": 0,
        "connected_at": time.time(),
    }
    sessions[session_id] = session_data

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)

            if msg["type"] == "frame":
                response = await _process_frame(msg, session_data)
                await websocket.send_text(json.dumps(response))

            elif msg["type"] == "config":
                _apply_config(msg, session_data)
                await websocket.send_text(json.dumps({"type": "config_ack"}))
            elif msg["type"] == "reset_reps":
                tracker.reset_reps()
                await websocket.send_text(json.dumps({"type": "reps_reset", "reps": 0}))

            elif msg["type"] == "force_stop":
                session = tracker.force_stop_lift()
                if session:
                    athlete_mgr.record_session_summary(session)
                    payload = _session_summary(session)
                    await websocket.send_text(json.dumps({
                        "type": "lift_complete",
                        "session": payload,
                    }))
            
            elif msg["type"] == "export":
                await _handle_export(msg, session_data, websocket)

            elif msg["type"] == "calibrate":
                _handle_calibrate(msg, session_data)
                await websocket.send_text(json.dumps({"type": "calibrate_ack"}))

    except WebSocketDisconnect:
        pass
    finally:
        sessions.pop(session_id, None)


async def _process_frame(msg: dict, sd: dict) -> dict:
    tracker: BarbellTracker = sd["tracker"]
    athlete_mgr: AthleteManager = sd["athlete_mgr"]

    # Decode base64 JPEG frame from browser
    img_data = base64.b64decode(msg["data"])
    nparr = np.frombuffer(img_data, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return {"type": "error", "message": "Could not decode frame"}

    # Run tracking
    result = tracker.process_frame(
        frame,
        athlete_id=sd["athlete_id"],
        lift_type=sd["lift_type"],
    )
    overlay = tracker.draw_overlay(frame, result)

    # Encode annotated frame back to JPEG
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, 75]
    _, buf = cv2.imencode(".jpg", overlay, encode_params)
    b64 = base64.b64encode(buf).decode("utf-8")

    sd["frame_count"] += 1

    response = {
        "type": "frame",
        "image": b64,
        "detected": result["detected"],
        "recording": result["recording"],
        "velocity": round(result["velocity"], 1),
        "reps": result["reps"],
        "rep_counted": result.get("rep_counted", False),
        "phase": result.get("phase", ""),
        "phase_reps": result.get("phase_reps", {}),
        "marker_id": result.get("marker_id"),
        "frame": sd["frame_count"],
    }

    # Trail points for JS canvas drawing
    trail = tracker.get_trail_points(tracker.current_session)
    if trail:
        response["trail"] = [[int(p.x), int(p.y)] for p in trail]

    # Completed lift notification
    if result.get("just_completed"):
        session = result["just_completed"]
        athlete_mgr.record_session_summary(session)
        response["lift_complete"] = _session_summary(session)

    return response


def _session_summary(session) -> dict:
    return {
        "lift_type": session.lift_type,
        "athlete_id": session.athlete_id,
        "duration_s": round(session.duration(), 2),
        "peak_velocity": round(session.peak_velocity(), 1),
        "path_deviation_px": round(session.path_deviation(), 1),
        "points": len(session.points),
        "path": [[int(p.x), int(p.y)] for p in session.points],
        "velocities": [round(p.velocity, 1) for p in session.points],
        "timestamps": [round(p.timestamp - session.start_time, 3) for p in session.points],
        "reps": session.reps,
    }


def _apply_config(msg: dict, sd: dict):
    tracker: BarbellTracker = sd["tracker"]
    if "lift_type" in msg:
        sd["lift_type"] = msg["lift_type"]
    if "athlete_id" in msg:
        sd["athlete_id"] = msg["athlete_id"]
    if "hsv_lower" in msg and "hsv_upper" in msg:
        tracker.set_hsv_range(
            np.array(msg["hsv_lower"], dtype=np.uint8),
            np.array(msg["hsv_upper"], dtype=np.uint8),
        )
    if "start_threshold" in msg:
        tracker.MOTION_START_THRESHOLD = msg["start_threshold"]
    if "idle_frames" in msg:
        tracker.IDLE_THRESHOLD = msg["idle_frames"]


def _handle_calibrate(msg: dict, sd: dict):
    """Auto-calibrate HSV from a sampled pixel region."""
    tracker: BarbellTracker = sd["tracker"]
    if "hsv_sample" in msg:
        # Browser sends average HSV of tapped region
        h, s, v = msg["hsv_sample"]
        margin_h, margin_s, margin_v = 15, 60, 60
        tracker.hsv_lower = np.array([
            max(0, h - margin_h), max(0, s - margin_s), max(0, v - margin_v)
        ], dtype=np.uint8)
        tracker.hsv_upper = np.array([
            min(180, h + margin_h), min(255, s + margin_s), min(255, v + margin_v)
        ], dtype=np.uint8)


async def _handle_export(msg: dict, sd: dict, websocket: WebSocket):
    tracker: BarbellTracker = sd["tracker"]
    if not tracker.completed_sessions:
        await websocket.send_text(json.dumps({
            "type": "export_result",
            "error": "No completed sessions to export.",
        }))
        return

    session = tracker.completed_sessions[-1]
    fmt = msg.get("format", "csv")
    os.makedirs("exports", exist_ok=True)

    if fmt == "csv":
        path = export_csv(session)
    else:
        path = export_json(session)

    # Read file and send as base64 download
    with open(path, "rb") as f:
        content = base64.b64encode(f.read()).decode()

    await websocket.send_text(json.dumps({
        "type": "export_result",
        "filename": os.path.basename(path),
        "content": content,
        "format": fmt,
    }))


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)

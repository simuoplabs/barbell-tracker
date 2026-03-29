"""
tracker/barbell_tracker.py
Core tracking engine: HSV color detection, contour finding,
path recording, velocity calculation, and lift auto-detection.
"""

import cv2
import numpy as np
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrackPoint:
    x: float
    y: float
    timestamp: float
    velocity: float = 0.0  # pixels/second


@dataclass
class LiftSession:
    athlete_id: str
    lift_type: str
    start_time: float
    points: list = field(default_factory=list)
    end_time: Optional[float] = None
    completed: bool = False

    def duration(self) -> float:
        if self.end_time:
            return self.end_time - self.start_time
        return time.time() - self.start_time

    def peak_velocity(self) -> float:
        if not self.points:
            return 0.0
        return max(p.velocity for p in self.points)

    def path_deviation(self) -> float:
        """Horizontal deviation from start to end (bar path straightness)."""
        if len(self.points) < 2:
            return 0.0
        xs = [p.x for p in self.points]
        return max(xs) - min(xs)


class BarbellTracker:
    """
    Tracks barbell using HSV color masking on the weight plates.
    Typical barbell plates appear as a gray/silver or colored disc.
    Users can calibrate the HSV range via the GUI.
    """

    def __init__(self):
        # Default HSV range tuned for silver/gray barbell plates
        # Hue: 0-180, Sat: 0-255, Val: 0-255
        self.hsv_lower = np.array([0, 0, 120])
        self.hsv_upper = np.array([180, 60, 255])

        # Minimum contour area to avoid noise
        self.min_area = 800
        self.max_area = 50000

        # Tracking state
        self.position_history: deque = deque(maxlen=150)  # last 5s at 30fps
        self.current_session: Optional[LiftSession] = None
        self.completed_sessions: list = []

        # Lift detection parameters
        self.recording = False
        self.idle_frames = 0
        self.IDLE_THRESHOLD = 45          # frames of stillness to end lift
        self.MOTION_START_THRESHOLD = 8   # px/frame to trigger start
        self.MOTION_END_THRESHOLD = 4     # px/frame sustained to end
        self.MIN_LIFT_FRAMES = 20         # minimum frames to count as a lift

        # Smoothing
        self.smooth_positions: deque = deque(maxlen=5)

        # Visualization settings
        self.trail_length = 60  # frames of trail to draw
        self.show_mask = False

        # Calibration mode
        self.calibrating = False
        self.calibration_roi = None

    def set_hsv_range(self, lower: np.ndarray, upper: np.ndarray):
        self.hsv_lower = lower
        self.hsv_upper = upper

    def detect_barbell(self, frame: np.ndarray) -> Optional[tuple]:
        """
        Detect barbell center in frame.
        Returns (cx, cy, radius) or None if not found.
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # Pick the most circular contour in valid area range
        best = None
        best_score = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > self.max_area:
                continue

            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue

            circularity = 4 * np.pi * area / (perimeter ** 2)
            score = circularity * area

            if score > best_score:
                best_score = score
                best = cnt

        if best is None:
            return None

        M = cv2.moments(best)
        if M["m00"] == 0:
            return None

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        radius = int(np.sqrt(cv2.contourArea(best) / np.pi))

        self.smooth_positions.append((cx, cy))
        if len(self.smooth_positions) >= 2:
            avg_x = int(np.mean([p[0] for p in self.smooth_positions]))
            avg_y = int(np.mean([p[1] for p in self.smooth_positions]))
            return avg_x, avg_y, radius

        return cx, cy, radius

    def _calc_velocity(self, x: float, y: float, t: float) -> float:
        """Pixels per second between last two points."""
        if len(self.position_history) < 1:
            return 0.0
        prev = self.position_history[-1]
        dt = t - prev.timestamp
        if dt <= 0:
            return 0.0
        dx = x - prev.x
        dy = y - prev.y
        return np.sqrt(dx**2 + dy**2) / dt

    def process_frame(
        self, frame: np.ndarray, athlete_id: str = "default", lift_type: str = "Squat"
    ) -> dict:
        """
        Main processing call. Returns a result dict with:
        - detected: bool
        - position: (x, y) or None
        - velocity: float
        - recording: bool
        - session: LiftSession or None
        - mask: ndarray (if show_mask)
        """
        result = {
            "detected": False,
            "position": None,
            "velocity": 0.0,
            "recording": self.recording,
            "session": self.current_session,
            "just_completed": None,
        }

        detection = self.detect_barbell(frame)

        if detection is None:
            self.idle_frames += 1
            self._check_lift_end()
            return result

        cx, cy, radius = detection
        t = time.time()
        velocity = self._calc_velocity(cx, cy, t)

        point = TrackPoint(x=cx, y=cy, timestamp=t, velocity=velocity)
        self.position_history.append(point)

        result["detected"] = True
        result["position"] = (cx, cy)
        result["velocity"] = velocity
        result["radius"] = radius

        # Lift auto-detection
        if not self.recording:
            if velocity > self.MOTION_START_THRESHOLD:
                self._start_lift(athlete_id, lift_type)
        else:
            self.current_session.points.append(point)
            if velocity < self.MOTION_END_THRESHOLD:
                self.idle_frames += 1
            else:
                self.idle_frames = 0

            completed = self._check_lift_end()
            if completed:
                result["just_completed"] = completed

        result["recording"] = self.recording
        result["session"] = self.current_session
        return result

    def _start_lift(self, athlete_id: str, lift_type: str):
        self.recording = True
        self.idle_frames = 0
        self.current_session = LiftSession(
            athlete_id=athlete_id,
            lift_type=lift_type,
            start_time=time.time(),
            points=list(self.position_history)[-5:],  # include recent lead-up
        )

    def _check_lift_end(self) -> Optional[LiftSession]:
        if not self.recording:
            return None
        if self.idle_frames < self.IDLE_THRESHOLD:
            return None
        if len(self.current_session.points) < self.MIN_LIFT_FRAMES:
            # Too short, discard
            self.recording = False
            self.current_session = None
            self.idle_frames = 0
            return None

        session = self.current_session
        session.end_time = time.time()
        session.completed = True
        self.completed_sessions.append(session)
        self.recording = False
        self.current_session = None
        self.idle_frames = 0
        return session

    def force_stop_lift(self) -> Optional[LiftSession]:
        """Manually stop recording."""
        if not self.recording or not self.current_session:
            return None
        return self._check_lift_end() or self._force_complete()

    def _force_complete(self) -> Optional[LiftSession]:
        session = self.current_session
        if session:
            session.end_time = time.time()
            session.completed = True
            self.completed_sessions.append(session)
        self.recording = False
        self.current_session = None
        self.idle_frames = 0
        return session

    def get_trail_points(self, session: Optional[LiftSession] = None) -> list:
        """Return recent trail points for drawing."""
        if session:
            return session.points[-self.trail_length:]
        return list(self.position_history)[-self.trail_length:]

    def calibrate_from_roi(self, frame: np.ndarray, roi: tuple):
        """Sample HSV from ROI and auto-set detection range."""
        x, y, w, h = roi
        roi_crop = frame[y:y+h, x:x+w]
        hsv_roi = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2HSV)

        mean_h = np.mean(hsv_roi[:, :, 0])
        mean_s = np.mean(hsv_roi[:, :, 1])
        mean_v = np.mean(hsv_roi[:, :, 2])

        margin_h, margin_s, margin_v = 15, 60, 60
        self.hsv_lower = np.array([
            max(0, mean_h - margin_h),
            max(0, mean_s - margin_s),
            max(0, mean_v - margin_v)
        ], dtype=np.uint8)
        self.hsv_upper = np.array([
            min(180, mean_h + margin_h),
            min(255, mean_s + margin_s),
            min(255, mean_v + margin_v)
        ], dtype=np.uint8)

        return self.hsv_lower.copy(), self.hsv_upper.copy()

    def draw_overlay(self, frame: np.ndarray, result: dict) -> np.ndarray:
        """Draw pathline, dot, and velocity text onto frame."""
        overlay = frame.copy()
        trail = self.get_trail_points(self.current_session)

        # Draw trail line
        if len(trail) > 1:
            pts = [(int(p.x), int(p.y)) for p in trail]
            for i in range(1, len(pts)):
                alpha = i / len(pts)
                color = (
                    int(255 * (1 - alpha)),
                    int(180 * alpha),
                    255,
                )
                cv2.line(overlay, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)

        if result["detected"]:
            cx, cy = result["position"]
            radius = result.get("radius", 12)
            color = (0, 255, 128) if self.recording else (200, 200, 200)
            cv2.circle(overlay, (cx, cy), radius, color, 2, cv2.LINE_AA)
            cv2.circle(overlay, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)

            # Velocity text
            vel_text = f"{result['velocity']:.1f} px/s"
            cv2.putText(overlay, vel_text, (cx + radius + 6, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Recording indicator
        if self.recording:
            cv2.circle(overlay, (20, 20), 8, (0, 60, 255), -1)
            cv2.putText(overlay, "REC", (34, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 60, 255), 1, cv2.LINE_AA)

        return overlay

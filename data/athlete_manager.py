"""
data/athlete_manager.py
Manages athlete profiles and session history with JSON persistence.
"""

import json
import os
from dataclasses import dataclass, asdict, field
from typing import Optional


@dataclass
class Athlete:
    id: str
    name: str
    created_at: str
    notes: str = ""
    sessions: list = field(default_factory=list)  # list of saved session summaries


class AthleteManager:
    DATA_FILE = "data/athletes.json"

    def __init__(self):
        os.makedirs("data", exist_ok=True)
        self.athletes: dict[str, Athlete] = {}
        self.current_athlete_id: Optional[str] = None
        self.load()

        if not self.athletes:
            self.add_athlete("athlete_1", "Athlete 1")

    def add_athlete(self, aid: str, name: str, notes: str = "") -> Athlete:
        from datetime import datetime
        athlete = Athlete(
            id=aid,
            name=name,
            created_at=datetime.now().isoformat(),
            notes=notes,
        )
        self.athletes[aid] = athlete
        self.save()
        return athlete

    def get_athlete(self, aid: str) -> Optional[Athlete]:
        return self.athletes.get(aid)

    def list_athletes(self) -> list[Athlete]:
        return list(self.athletes.values())

    def set_current(self, aid: str):
        if aid in self.athletes:
            self.current_athlete_id = aid

    def current_athlete(self) -> Optional[Athlete]:
        if self.current_athlete_id:
            return self.athletes.get(self.current_athlete_id)
        if self.athletes:
            return list(self.athletes.values())[0]
        return None

    def record_session_summary(self, session, video_path: str = ""):
        """Save a summary of a completed lift session."""
        if session.athlete_id not in self.athletes:
            return
        from datetime import datetime
        summary = {
            "lift_type": session.lift_type,
            "date": datetime.fromtimestamp(session.start_time).isoformat(),
            "duration_s": round(session.duration(), 2),
            "peak_velocity": round(session.peak_velocity(), 2),
            "path_deviation_px": round(session.path_deviation(), 1),
            "points": len(session.points),
            "video": video_path,
        }
        self.athletes[session.athlete_id].sessions.append(summary)
        self.save()

    def save(self):
        data = {aid: asdict(a) for aid, a in self.athletes.items()}
        with open(self.DATA_FILE, "w") as f:
            json.dump(data, f, indent=2)

    def load(self):
        if not os.path.exists(self.DATA_FILE):
            return
        try:
            with open(self.DATA_FILE) as f:
                data = json.load(f)
            for aid, adict in data.items():
                self.athletes[aid] = Athlete(**adict)
        except Exception:
            pass

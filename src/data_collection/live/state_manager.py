"""Live session state manager with duplicate filtering and stale-data detection."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Set
from src.data_collection.live.schemas import DriverLiveState, LiveSessionState, LiveTimingMessage, OperatingMode


class LiveStateManager:
    """Maintains LiveSessionState from parsed LiveTimingMessages."""

    def __init__(self, mode: OperatingMode = OperatingMode.LATEST_AVAILABLE, stale_after_s: float = 15.0):
        self.state = LiveSessionState(mode=mode)
        self.stale_after_s = stale_after_s
        self._seen_ids: Set[str] = set()

    def apply_message(self, msg: LiveTimingMessage) -> bool:
        """Apply a parsed message to the live state. Returns False if duplicate."""
        if msg.message_id:
            if msg.message_id in self._seen_ids:
                self.state.duplicate_count += 1
                return False
            self._seen_ids.add(msg.message_id)

        self.state.message_count += 1
        self.state.last_update_utc = msg.timestamp_utc

        topic = msg.topic
        p = msg.payload

        if topic == "TimingData":
            for drv_num, info in p.get("Lines", {}).items():
                drv = self.state.drivers.setdefault(str(drv_num), DriverLiveState(driver_number=str(drv_num)))
                if "Position" in info:
                    drv.position = int(info["Position"])
                if "LastLapTime" in info:
                    drv.last_lap = str(info["LastLapTime"])
                if "BestLapTime" in info:
                    drv.best_lap = str(info["BestLapTime"])
                if "GapToLeader" in info:
                    drv.gap_to_leader = str(info["GapToLeader"])
                if "InPit" in info:
                    drv.in_pit = bool(info["InPit"])
                if "Compound" in info:
                    drv.compound = str(info["Compound"])
        elif topic == "CarData":
            drv_num = str(p.get("DriverNumber", ""))
            if drv_num:
                drv = self.state.drivers.setdefault(drv_num, DriverLiveState(driver_number=drv_num))
                for k, attr in (("Speed", "speed"), ("RPM", "rpm"), ("nGear", "gear"), ("Throttle", "throttle"), ("Brake", "brake"), ("DRS", "drs")):
                    if k in p and p[k] is not None:
                        setattr(drv, attr, float(p[k]) if attr in ("speed", "rpm", "throttle", "brake") else int(p[k]))
        elif topic == "Position":
            drv_num = str(p.get("DriverNumber", ""))
            if drv_num:
                drv = self.state.drivers.setdefault(drv_num, DriverLiveState(driver_number=drv_num))
                if "X" in p and "Y" in p:
                    drv.x = float(p["X"])
                    drv.y = float(p["Y"])
        elif topic == "TrackStatus":
            self.state.track_status = str(p.get("Status", self.state.track_status))
        elif topic == "SessionStatus":
            self.state.session_status = str(p.get("Status", self.state.session_status))
        elif topic == "RaceControlMessages":
            self.state.race_control_messages.append({"timestamp_utc": msg.timestamp_utc, **p})

        return True

    def is_stale(self, now_utc: datetime | None = None) -> bool:
        """Return True if no update has been received within stale_after_s."""
        if not self.state.last_update_utc:
            return True
        now = now_utc or datetime.now(timezone.utc)
        last = datetime.fromisoformat(self.state.last_update_utc.replace("Z", "+00:00"))
        return (now - last).total_seconds() > self.stale_after_s

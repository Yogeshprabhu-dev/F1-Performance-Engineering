"""Schemas and operating modes for real-time F1 live timing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class OperatingMode(str, Enum):
    LIVE = "LIVE"
    LIVE_RECORDING = "LIVE_RECORDING"
    LATEST_AVAILABLE = "LATEST_AVAILABLE"
    LIVE_REPLAY = "LIVE_REPLAY"
    DISCONNECTED = "DISCONNECTED"
    STALE = "STALE"


@dataclass
class LiveTimingMessage:
    """Normalized incoming live timing message."""

    topic: str
    payload: Dict[str, Any]
    timestamp_utc: str
    message_id: Optional[str] = None


@dataclass
class DriverLiveState:
    """Current live state for a single driver."""

    driver_number: str
    driver_code: str = ""
    team: str = ""
    position: Optional[int] = None
    last_lap: Optional[str] = None
    best_lap: Optional[str] = None
    gap_to_leader: Optional[str] = None
    interval: Optional[str] = None
    compound: Optional[str] = None
    tyre_age: Optional[int] = None
    in_pit: bool = False
    speed: Optional[float] = None
    rpm: Optional[float] = None
    gear: Optional[int] = None
    throttle: Optional[float] = None
    brake: Optional[float] = None
    drs: Optional[int] = None
    x: Optional[float] = None
    y: Optional[float] = None


@dataclass
class LiveSessionState:
    """Aggregated live session state."""

    mode: OperatingMode = OperatingMode.LATEST_AVAILABLE
    event_name: str = "Unknown"
    session_type: str = "Unknown"
    session_status: str = "Unknown"
    track_status: str = "Unknown"
    current_lap: int = 0
    last_update_utc: Optional[str] = None
    message_count: int = 0
    duplicate_count: int = 0
    validation_errors: int = 0
    drivers: Dict[str, DriverLiveState] = field(default_factory=dict)
    race_control_messages: List[Dict[str, Any]] = field(default_factory=list)

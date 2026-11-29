"""Historical replay client and stateful playback controller for LIVE_REPLAY mode."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from src.data_collection.live.schemas import LiveSessionState, OperatingMode
from src.data_collection.live.state_manager import LiveStateManager
from src.data_collection.live.stream_parser import parse_raw_message


class LiveReplayController:
    """Stateful step-by-step replay controller reusing stream_parser and LiveStateManager."""

    def __init__(self, lines: List[str], source_name: str = "uploaded"):
        self.lines = [ln for ln in lines if ln.strip()]
        self.source_name = source_name
        self.index = 0
        self.is_playing = False
        self.is_paused = False
        self.speed = 1.0
        self.manager = LiveStateManager(mode=OperatingMode.LIVE_REPLAY)

    @classmethod
    def from_file(cls, file_path: str | Path) -> "LiveReplayController":
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Replay file not found: {path}")
        return cls(path.read_text(encoding="utf-8").splitlines(), source_name=path.name)

    def start(self) -> None:
        self.is_playing = True
        self.is_paused = False

    def pause(self) -> None:
        self.is_paused = True

    def resume(self) -> None:
        if self.is_playing:
            self.is_paused = False

    def stop(self) -> None:
        self.index = 0
        self.is_playing = False
        self.is_paused = False
        self.manager = LiveStateManager(mode=OperatingMode.LIVE_REPLAY)

    def step(self, count: Optional[int] = None) -> int:
        """Process up to `count` messages (scaled by speed if count is None)."""
        if not self.is_playing or self.is_paused:
            return 0
        batch = count if count is not None else max(1, int(round(10 * self.speed)))
        processed = 0
        while self.index < len(self.lines) and processed < batch:
            raw = self.lines[self.index]
            self.index += 1
            msg = parse_raw_message(raw)
            if msg is None:
                self.manager.state.validation_errors += 1
            else:
                self.manager.apply_message(msg)
            processed += 1
        if self.index >= len(self.lines):
            self.is_playing = False
        return processed

    @property
    def progress(self) -> float:
        return (self.index / len(self.lines)) if self.lines else 0.0

    @property
    def state(self) -> LiveSessionState:
        return self.manager.state


def replay_live_file(file_path: str | Path) -> LiveSessionState:
    """Replay an entire recorded JSON-lines live timing file under LIVE_REPLAY mode."""
    ctrl = LiveReplayController.from_file(file_path)
    ctrl.start()
    ctrl.step(count=len(ctrl.lines) + 1)
    return ctrl.state

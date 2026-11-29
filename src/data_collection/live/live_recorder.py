"""Raw live-timing recorder wrapping FastF1 SignalRClient."""

from __future__ import annotations

from pathlib import Path
from fastf1.livetiming.client import SignalRClient


def create_live_recorder(
    output_file: str | Path,
    filemode: str = "a",
    timeout: int = 60,
) -> SignalRClient:
    """Create a FastF1 SignalRClient writing raw messages to data/raw/live/..."""
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    return SignalRClient(filename=str(path), filemode=filemode, timeout=timeout)

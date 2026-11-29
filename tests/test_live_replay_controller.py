"""Tests for LiveReplayController (start, pause, resume, stop, speed, invalid/missing)."""

import json
import pytest
from src.data_collection.live.replay_client import LiveReplayController
from src.data_collection.live.schemas import OperatingMode


def test_replay_controller_lifecycle(tmp_path):
    lines = [
        json.dumps({"topic": "TimingData", "message_id": "1", "timestamp_utc": "2024-11-03T15:00:00Z", "payload": {"Lines": {"1": {"Position": 1, "LastLapTime": "1:20.000"}}}}),
        json.dumps({"topic": "CarData", "message_id": "2", "timestamp_utc": "2024-11-03T15:00:01Z", "payload": {"DriverNumber": "1", "Speed": 300.0}}),
        "BAD_JSON",
        json.dumps({"topic": "RaceControlMessages", "message_id": "3", "timestamp_utc": "2024-11-03T15:00:02Z", "payload": {"Message": "GREEN LIGHT"}}),
    ]
    p = tmp_path / "rec.jsonl"
    p.write_text("\n".join(lines), encoding="utf-8")

    ctrl = LiveReplayController.from_file(p)
    assert ctrl.state.mode == OperatingMode.LIVE_REPLAY
    assert ctrl.step(1) == 0  # not started yet

    ctrl.start()
    ctrl.speed = 2.0
    assert ctrl.step(2) == 2
    assert ctrl.state.drivers["1"].speed == 300.0

    ctrl.pause()
    assert ctrl.step(1) == 0
    ctrl.resume()
    assert ctrl.step(2) == 2
    assert ctrl.state.validation_errors == 1
    assert len(ctrl.state.race_control_messages) == 1
    assert ctrl.progress == 1.0

    ctrl.stop()
    assert ctrl.index == 0
    assert ctrl.state.message_count == 0


def test_replay_missing_file():
    with pytest.raises(FileNotFoundError):
        LiveReplayController.from_file("nonexistent_recording.jsonl")

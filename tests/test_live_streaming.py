"""Tests for live streaming parser, state manager, reconnect, and replay."""

import json
from datetime import datetime, timedelta, timezone

from src.data_collection.live.schemas import OperatingMode
from src.data_collection.live.stream_parser import parse_raw_message
from src.data_collection.live.state_manager import LiveStateManager
from src.data_collection.live.reconnect_manager import ReconnectManager
from src.data_collection.live.replay_client import replay_live_file


def test_parse_and_state_updates(tmp_path):
    lines = [
        json.dumps({"topic": "TimingData", "message_id": "m1", "timestamp_utc": "2024-11-03T15:00:00Z", "payload": {"Lines": {"1": {"Position": 1, "LastLapTime": "1:20.123", "Compound": "INTERMEDIATE"}}}}),
        json.dumps({"topic": "TimingData", "message_id": "m1", "timestamp_utc": "2024-11-03T15:00:00Z", "payload": {"Lines": {"1": {"Position": 1}}}}),  # duplicate
        json.dumps({"topic": "CarData", "message_id": "m2", "timestamp_utc": "2024-11-03T15:00:01Z", "payload": {"DriverNumber": "1", "Speed": 295.0, "nGear": 7, "Throttle": 100.0}}),
        json.dumps({"topic": "Position", "message_id": "m3", "timestamp_utc": "2024-11-03T15:00:02Z", "payload": {"DriverNumber": "1", "X": 1200.0, "Y": -450.0}}),
        json.dumps({"topic": "TrackStatus", "message_id": "m4", "timestamp_utc": "2024-11-03T15:00:03Z", "payload": {"Status": "Yellow"}}),
        json.dumps({"topic": "RaceControlMessages", "message_id": "m5", "timestamp_utc": "2024-11-03T15:00:04Z", "payload": {"Message": "YELLOW IN SECTOR 2"}}),
        "INVALID_JSON_LINE",
    ]
    replay_file = tmp_path / "live_sample.jsonl"
    replay_file.write_text("\n".join(lines), encoding="utf-8")

    state = replay_live_file(replay_file)
    assert state.mode == OperatingMode.LIVE_REPLAY
    assert state.message_count == 5
    assert state.duplicate_count == 1
    assert state.validation_errors == 1
    assert state.drivers["1"].position == 1
    assert state.drivers["1"].speed == 295.0
    assert state.drivers["1"].x == 1200.0
    assert state.track_status == "Yellow"
    assert len(state.race_control_messages) == 1


def test_stale_detection_and_reconnect():
    mgr = LiveStateManager(mode=OperatingMode.LIVE, stale_after_s=10.0)
    msg = parse_raw_message(json.dumps({"topic": "SessionStatus", "timestamp_utc": "2024-11-03T15:00:00Z", "payload": {"Status": "Started"}}))
    assert msg is not None
    mgr.apply_message(msg)
    future = datetime(2024, 11, 3, 15, 0, 20, tzinfo=timezone.utc)
    assert mgr.is_stale(now_utc=future) is True

    rc = ReconnectManager(max_attempts=3, base_delay_s=1.0, max_delay_s=4.0)
    assert rc.can_retry()
    assert rc.next_delay() == 1.0
    assert rc.next_delay() == 2.0
    assert rc.next_delay() == 4.0
    assert not rc.can_retry()
    rc.reset()
    assert rc.can_retry()

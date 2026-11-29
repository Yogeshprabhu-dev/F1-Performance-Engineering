"""Environment, configuration, and utility smoke tests."""

from pathlib import Path
from src.utils.file_manager import load_settings, ensure_directories
from src.utils.time_utils import to_utc_timestamp, timedelta_to_seconds, format_lap_time


def test_load_settings():
    settings = load_settings()
    assert settings["project"]["name"] == "F1 Performance Engineering"
    assert settings["environment"]["timezone"] == "UTC"


def test_ensure_directories():
    settings = load_settings()
    ensure_directories(settings)
    assert Path("data/raw").exists()
    assert Path("data/processed").exists()
    assert Path("data/manifests").exists()


def test_time_utils():
    assert to_utc_timestamp(None) is None
    ts = to_utc_timestamp("2024-11-03T15:30:00Z")
    assert ts is not None and str(ts.tz) == "UTC"
    assert timedelta_to_seconds("0 days 00:01:32.450") == 92.45
    assert timedelta_to_seconds(None) is None
    assert format_lap_time(92.45) == "1:32.450"
    assert format_lap_time(None) == "N/A"

"""Tests for dashboard data_loader and pages_core analytical helpers."""

import pandas as pd
from dashboard.data_loader import load_manifest
from dashboard.pages_core import compute_lap_comparison, prepare_telemetry_comparison


def test_load_manifest():
    df = load_manifest()
    assert not df.empty
    assert len(df) == 240


def test_compute_lap_comparison():
    laps = pd.DataFrame({
        "Driver": ["VER", "VER", "LEC", "LEC"],
        "LapNumber": [1, 2, 1, 2],
        "LapTimeSeconds": [90.0, 89.5, 90.2, None],
        "Sector1TimeSeconds": [29.0, 28.8, 29.1, None],
        "Sector2TimeSeconds": [38.0, 37.9, 38.1, None],
        "Sector3TimeSeconds": [23.0, 22.8, 23.0, None],
    })
    res = compute_lap_comparison(laps, "VER", "LEC", lap_a=1, lap_b=1)
    assert res["excluded_a"] == 0
    assert res["excluded_b"] == 1
    assert abs(res["selected_delta_s"] - (-0.2)) < 1e-6


def test_prepare_telemetry_comparison():
    tel = pd.DataFrame({"Distance": [0.0, 10.0, 20.0], "Speed": [100.0, 150.0, 200.0]})
    out = prepare_telemetry_comparison(tel)
    assert not out["driver_a"].empty
    assert out["driver_b"].empty

"""Tests for multi-driver comparison and telemetry alignment."""

import pandas as pd
from src.analysis.driver_comparison import compare_drivers
from src.engineering.telemetry_pipeline import align_telemetry_by_distance


def test_compare_all_drivers():
    df = pd.DataFrame({
        "Driver": ["VER", "VER", "LEC", "LEC", "NOR", "PIA"],
        "LapNumber": [1, 2, 1, 2, 1, 1],
        "LapTime": [90.1, 89.8, 90.0, 90.2, 90.5, None],
    })
    res = compare_drivers(df)
    assert len(res) == 4  # all 4 drivers included, not just 2
    assert res.iloc[0]["Driver"] == "VER"
    assert res.iloc[0]["BestLapSeconds"] == 89.8
    pia = res[res["Driver"] == "PIA"].iloc[0]
    assert pia["MissingLapTimes"] == 1


def test_telemetry_alignment_flags_large_gaps():
    tel = pd.DataFrame({
        "Distance": [0.0, 10.0, 20.0, 200.0, 210.0],
        "Speed": [100.0, 120.0, 140.0, 250.0, 260.0],
    })
    aligned = align_telemetry_by_distance(tel, distance_step_m=10.0, max_gap_m=30.0)
    assert not aligned.empty
    assert aligned["is_large_gap"].any()
    assert aligned.loc[aligned["is_large_gap"], "Speed"].isna().all()

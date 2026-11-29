"""Tests for tyre degradation and race-condition timestamp handling."""

import pandas as pd
from src.analysis.tyre_analysis import summarize_tyre_stints, evaluate_linear_degradation_cv
from src.analysis.race_conditions import classify_sector_timestamps, TIMESTAMP_UNAVAILABLE


def test_tyre_stint_summary_and_cv():
    df = pd.DataFrame({
        "Driver": ["VER"] * 6 + ["LEC"] * 6,
        "Stint": [1] * 12,
        "Compound": ["SOFT"] * 6 + ["MEDIUM"] * 6,
        "TyreLife": [1, 2, 3, 4, 5, 6] * 2,
        "LapTimeSeconds": [90.0, 90.2, 90.4, 90.6, 90.8, 91.0, 91.0, 91.1, 91.2, 91.3, 91.4, 91.5],
        "EventName": ["RaceA"] * 6 + ["RaceB"] * 6,
    })
    summary = summarize_tyre_stints(df)
    assert len(summary) == 2
    assert summary["DegSlopeSecPerLap"].notna().all()

    cv = evaluate_linear_degradation_cv(df, group_col="EventName")
    assert "mae" in cv and "rmse" in cv and "r2" in cv


def test_race_condition_preserves_missing_timestamps():
    df = pd.DataFrame({
        "Driver": ["GAS", "GAS", "LEC", "BOT", "BOT", "VER"],
        "LapNumber": [32, 32, 40, 42, 42, 10],
        "Sector": [1, 2, 1, 2, 3, 1],
        "sector_start_utc": ["2024-11-03T16:00:00Z", None, "2024-11-03T16:10:00Z", None, "2024-11-03T16:12:00Z", "2024-11-03T15:40:00Z"],
        "sector_end_utc": [None, "2024-11-03T16:01:00Z", None, "2024-11-03T16:12:30Z", None, "2024-11-03T15:40:30Z"],
    })
    res = classify_sector_timestamps(df)
    assert len(res) == 6  # all 6 preserved
    assert (res["timestamp_status"] == TIMESTAMP_UNAVAILABLE).sum() == 5
    assert res["can_match_race_control"].sum() == 1

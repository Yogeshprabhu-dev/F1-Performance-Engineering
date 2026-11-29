"""Regression tests for Strategy Model V2 and empirical residual intervals."""

import pandas as pd
from src.strategy.calibration.model_v2 import compute_empirical_interval, predict_v2_candidate


def test_v2_pace_only_no_lookahead():
    laps = pd.DataFrame({
        "Driver": ["VER"] * 10,
        "LapNumber": list(range(1, 11)),
        "LapTimeSeconds": [90.0] * 5 + [120.0] * 5,
    })
    res = predict_v2_candidate(laps, "VER", prediction_lap=5, candidate="pace_only")
    assert res["predicted_s"] == 900.0  # 5*90 + 5*90, no look-ahead to 120s laps


def test_empirical_interval_experimental_flag():
    iv_small = compute_empirical_interval(5000.0, [10.0, -10.0, 5.0])
    assert iv_small["experimental"] is True
    iv_larger = compute_empirical_interval(5000.0, list(range(-12, 13)))
    assert iv_larger["experimental"] is False
    assert iv_larger["low_s"] < 5000.0 < iv_larger["high_s"]

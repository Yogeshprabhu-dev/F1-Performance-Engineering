"""Tests for strategy calibration, pit-loss, tyre deg, chronological reconstruction, and uncertainty."""

import pandas as pd
from src.strategy.calibration.pit_loss import classify_track_status, extract_pit_events, summarize_pit_loss
from src.strategy.calibration.tyre_calibration import calibrate_tyre_degradation
from src.strategy.calibration.reconstruction import reconstruct_race_chronological
from src.strategy.calibration.uncertainty import run_strategy_uncertainty
from src.strategy.simulation.race_simulator import StintPlan, StrategyConfig


def test_track_status_classification():
    assert classify_track_status("1") == "GREEN"
    assert classify_track_status("12") == "GREEN"
    assert classify_track_status("4") == "SC"
    assert classify_track_status("6") == "VSC"
    assert classify_track_status("5") == "RED"


def test_pit_events_and_summary():
    laps = pd.DataFrame({
        "Driver": ["VER"] * 10,
        "LapNumber": list(range(1, 11)),
        "LapTimeSeconds": [92.0, 92.1, 92.0, 91.9, 108.0, 100.0, 92.0, 92.1, 92.0, 92.0],
        "PitInTime": [None, None, None, None, "0 days 00:10:00", None, None, None, None, None],
        "PitOutTime": [None, None, None, None, None, "0 days 00:10:22", None, None, None, None],
        "TrackStatus": ["1"] * 10,
    })
    pits = extract_pit_events(laps, event_name="TestGP")
    assert len(pits) == 1
    assert pits.iloc[0]["Condition"] == "GREEN"
    assert pits.iloc[0]["PitTransit_s"] == 22.0
    summary = summarize_pit_loss(pits, min_samples=5)
    assert summary["fallback_used"] is True  # only 1 sample < 5


def test_tyre_calibration_flags_no_fuel_correction():
    laps = pd.DataFrame({
        "Driver": ["VER"] * 6,
        "Stint": [1] * 6,
        "Compound": ["SOFT"] * 6,
        "TyreLife": [1, 2, 3, 4, 5, 6],
        "LapTimeSeconds": [92.0, 92.1, 92.2, 92.3, 92.4, 92.5],
        "TrackStatus": ["1"] * 6,
    })
    res = calibrate_tyre_degradation(laps)
    assert res["fuel_corrected"] is False
    assert "SOFT" in res["compounds"]


def test_chronological_reconstruction_no_lookahead():
    laps = pd.DataFrame({
        "Driver": ["VER"] * 10,
        "LapNumber": list(range(1, 11)),
        "LapTimeSeconds": [90.0] * 5 + [120.0] * 5,  # future SC/slow laps at 6-10
    })
    res = reconstruct_race_chronological(laps, "VER", prediction_lap=5)
    assert res["observed_pace_s"] == 90.0  # did NOT peek at 120s laps 6-10


def test_uncertainty_monte_carlo():
    cfg = StrategyConfig(total_laps=50, base_lap_time_s=90.0, pit_loss_s=22.773)
    plans = {
        "1-Stop": [StintPlan("MEDIUM", 25), StintPlan("HARD", 25)],
        "2-Stop": [StintPlan("SOFT", 16), StintPlan("MEDIUM", 17), StintPlan("HARD", 17)],
    }
    unc = run_strategy_uncertainty(plans, cfg, n_sim=50)
    assert len(unc) == 2
    assert (unc["p05_low_s"] <= unc["median_time_s"]).all()
    assert (unc["median_time_s"] <= unc["p95_high_s"]).all()

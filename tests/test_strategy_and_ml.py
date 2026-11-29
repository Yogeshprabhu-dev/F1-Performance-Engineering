"""Tests for race strategy simulator and ML lap-time model."""

import pandas as pd
from src.strategy.simulation.race_simulator import StintPlan, StrategyConfig, compare_strategies
from src.models.training.lap_time_model import train_and_evaluate_lap_model, save_model_artifact


def test_race_strategy_comparison():
    cfg = StrategyConfig(total_laps=50, base_lap_time_s=90.0, pit_loss_s=22.0)
    plans = {
        "1-Stop M-H": [StintPlan("MEDIUM", 22), StintPlan("HARD", 28)],
        "2-Stop S-M-H": [StintPlan("SOFT", 14), StintPlan("MEDIUM", 18), StintPlan("HARD", 18)],
    }
    res = compare_strategies(plans, cfg)
    assert len(res) == 2
    assert "delta_to_best_s" in res.columns
    assert res.iloc[0]["delta_to_best_s"] == 0.0


def test_ml_lap_time_model_unseen_event(tmp_path):
    df = pd.DataFrame({
        "EventName": ["R1"] * 10 + ["R2"] * 10 + ["R3"] * 10,
        "TyreLife": list(range(1, 11)) * 3,
        "LapNumber": list(range(1, 11)) * 3,
        "LapTimeSeconds": [90.0 + 0.1 * i for i in range(1, 11)] * 3,
    })
    info = train_and_evaluate_lap_model(df, feature_cols=["TyreLife", "LapNumber"])
    assert info["test_metrics"]["mae"] < info["baseline_metrics"]["mae"]
    saved = save_model_artifact(info, output_dir=tmp_path)
    assert saved.exists()

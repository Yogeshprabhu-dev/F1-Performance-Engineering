"""Strategy Model V2: Evidence-based chronological candidates & empirical residual intervals."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd

from src.strategy.calibration.pit_loss import BASELINE_PIT_LOSS_S
from src.utils.time_utils import timedelta_to_seconds


def predict_v2_candidate(
    laps_df: pd.DataFrame,
    driver: str,
    prediction_lap: int,
    candidate: str = "pace_only",
    calibrated_pit_loss_s: float = BASELINE_PIT_LOSS_S,
    empirical_slope_s_per_lap: float = 0.0,
    expected_remaining_stops: int = 1,
) -> Dict[str, Any]:
    """Predict total race time at `prediction_lap` using only LapNumber <= prediction_lap."""
    drv_df = laps_df[laps_df["Driver"] == driver].sort_values("LapNumber").copy()
    if "LapTimeSeconds" not in drv_df.columns and "LapTime" in drv_df.columns:
        drv_df["LapTimeSeconds"] = drv_df["LapTime"].apply(timedelta_to_seconds)

    obs = drv_df[drv_df["LapNumber"] <= prediction_lap]
    valid = obs[obs["LapTimeSeconds"].notna() & (obs["LapTimeSeconds"] > 0)]
    if valid.empty:
        return {"error": "No valid laps observed."}

    actual_total = float(drv_df["LapTimeSeconds"].dropna().sum())
    total_laps = int(drv_df["LapNumber"].max())
    elapsed = float(obs["LapTimeSeconds"].dropna().sum())
    rem = max(0, total_laps - prediction_lap)

    clean = valid[valid["PitInTime"].isna()] if "PitInTime" in valid.columns else valid
    pace = float(clean["LapTimeSeconds"].median()) if not clean.empty else float(valid["LapTimeSeconds"].median())

    pits_done = int(obs["PitInTime"].notna().sum()) if "PitInTime" in obs.columns else 0
    rem_stops = max(0, expected_remaining_stops - pits_done) if "pit" in candidate else 0
    pit_add = rem_stops * calibrated_pit_loss_s
    tyre_add = sum(empirical_slope_s_per_lap * i for i in range(rem)) if "tyre" in candidate else 0.0

    pred = elapsed + rem * pace + pit_add + tyre_add
    return {
        "driver": driver,
        "candidate": candidate,
        "predicted_s": round(pred, 3),
        "actual_s": round(actual_total, 3),
        "signed_error_s": round(pred - actual_total, 3),
    }


def compute_empirical_interval(
    pred_s: float,
    past_residuals: List[float],
    alpha: float = 0.10,
) -> Dict[str, Any]:
    """Build conformal/empirical residual interval from strictly preceding races."""
    if len(past_residuals) < 5:
        return {"low_s": pred_s - 150.0, "high_s": pred_s + 150.0, "experimental": True, "n_residuals": len(past_residuals)}
    arr = np.array(past_residuals)
    q_low = float(np.quantile(arr, alpha / 2.0))
    q_high = float(np.quantile(arr, 1.0 - alpha / 2.0))
    return {
        "low_s": round(pred_s - q_high, 3),
        "high_s": round(pred_s - q_low, 3),
        "experimental": len(past_residuals) < 20,
        "n_residuals": len(past_residuals),
    }

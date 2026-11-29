"""Chronological historical race reconstruction and out-of-sample event validation."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd

from src.strategy.calibration.pit_loss import BASELINE_PIT_LOSS_S, extract_pit_events, summarize_pit_loss
from src.strategy.simulation.race_simulator import StrategyConfig, StintPlan, simulate_strategy
from src.utils.time_utils import timedelta_to_seconds


def reconstruct_race_chronological(
    laps_df: pd.DataFrame,
    driver: str,
    prediction_lap: int,
    pit_loss_s: float = BASELINE_PIT_LOSS_S,
) -> Dict[str, Any]:
    """Predict total race time at `prediction_lap` using ONLY LapNumber <= prediction_lap (no look-ahead)."""
    drv_df = laps_df[laps_df["Driver"] == driver].sort_values("LapNumber").copy()
    if "LapTimeSeconds" not in drv_df.columns and "LapTime" in drv_df.columns:
        drv_df["LapTimeSeconds"] = drv_df["LapTime"].apply(timedelta_to_seconds)

    observed_so_far = drv_df[drv_df["LapNumber"] <= prediction_lap]
    valid_so_far = observed_so_far[observed_so_far["LapTimeSeconds"].notna() & (observed_so_far["LapTimeSeconds"] > 0)]
    if valid_so_far.empty:
        return {"error": "No valid laps observed up to prediction_lap."}

    actual_total = float(drv_df["LapTimeSeconds"].dropna().sum())
    total_laps = int(drv_df["LapNumber"].max())
    elapsed_so_far = float(observed_so_far["LapTimeSeconds"].dropna().sum())
    rem_laps = max(0, total_laps - prediction_lap)

    clean_so_far = valid_so_far
    if "PitInTime" in clean_so_far.columns:
        clean_so_far = clean_so_far[clean_so_far["PitInTime"].isna()]
    pace_est = float(clean_so_far["LapTimeSeconds"].median()) if not clean_so_far.empty else float(valid_so_far["LapTimeSeconds"].median())

    # Predict remaining laps without peeking at future stints/SCs
    cfg = StrategyConfig(total_laps=max(1, rem_laps), base_lap_time_s=pace_est, pit_loss_s=pit_loss_s)
    rem_pred = simulate_strategy([StintPlan("MEDIUM", rem_laps)], cfg)["total_time_s"] if rem_laps > 0 else 0.0
    predicted_total = elapsed_so_far + float(rem_pred)

    return {
        "driver": driver,
        "prediction_lap": prediction_lap,
        "total_laps": total_laps,
        "observed_pace_s": round(pace_est, 3),
        "predicted_total_time_s": round(predicted_total, 3),
        "actual_total_time_s": round(actual_total, 3),
        "error_s": round(predicted_total - actual_total, 3),
    }


def evaluate_out_of_sample_races(
    race_manifest_df: pd.DataFrame,
    prediction_lap: int = 15,
    max_races: int = 10,
) -> Dict[str, Any]:
    """Leave-one-event-out pit-loss calibration & chronological race-time validation."""
    races = race_manifest_df.head(max_races).reset_index(drop=True)
    all_pits = []
    race_laps: Dict[str, pd.DataFrame] = {}

    for _, row in races.iterrows():
        ev = f"{int(row['season'])}_{row['event_name']}"
        df = pd.read_csv(row["laps_file"])
        df["LapTimeSeconds"] = df["LapTime"].apply(timedelta_to_seconds)
        race_laps[ev] = df
        pits = extract_pit_events(df, event_name=ev)
        if not pits.empty:
            all_pits.append(pits)

    pit_df = pd.concat(all_pits, ignore_index=True) if all_pits else pd.DataFrame()
    errors_cal: List[float] = []
    errors_base: List[float] = []
    drivers_eval = 0

    for ev, df in race_laps.items():
        train_pits = pit_df[pit_df["EventName"] != ev] if not pit_df.empty else pd.DataFrame()
        cal_summary = summarize_pit_loss(train_pits)
        cal_pit_loss = cal_summary["calibrated_green_pit_loss_s"]

        full_drivers = df.groupby("Driver")["LapNumber"].max()
        max_lap = int(df["LapNumber"].max())
        finisher_drivers = full_drivers[full_drivers == max_lap].index.tolist()
        for drv in finisher_drivers[:5]:
            res_cal = reconstruct_race_chronological(df, drv, prediction_lap, pit_loss_s=cal_pit_loss)
            res_base = reconstruct_race_chronological(df, drv, prediction_lap, pit_loss_s=BASELINE_PIT_LOSS_S)
            if "error_s" in res_cal:
                errors_cal.append(res_cal["error_s"])
                errors_base.append(res_base["error_s"])
                drivers_eval += 1

    def _stats(errs: List[float]) -> Dict[str, float]:
        if not errs:
            return {"mae": 0.0, "rmse": 0.0, "bias": 0.0, "median_ae": 0.0}
        a = np.array(errs)
        return {
            "mae": round(float(np.mean(np.abs(a))), 3),
            "rmse": round(float(np.sqrt(np.mean(a ** 2))), 3),
            "bias": round(float(np.mean(a)), 3),
            "median_ae": round(float(np.median(np.abs(a))), 3),
        }

    return {
        "races_evaluated": len(race_laps),
        "drivers_evaluated": drivers_eval,
        "valid_pit_stops": int(len(pit_df)),
        "calibrated_metrics": _stats(errors_cal),
        "baseline_metrics": _stats(errors_base),
    }

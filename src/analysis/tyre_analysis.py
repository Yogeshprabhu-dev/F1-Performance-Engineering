"""Tyre degradation and stint analysis across all compounds."""

from __future__ import annotations

from typing import Dict, Any
import numpy as np
import pandas as pd
from src.utils.time_utils import timedelta_to_seconds

VALID_COMPOUNDS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")


def summarize_tyre_stints(laps_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize stint length and lap-time evolution per driver, stint, and compound."""
    if laps_df is None or laps_df.empty:
        return pd.DataFrame()

    df = laps_df.copy()
    if "LapTimeSeconds" not in df.columns and "LapTime" in df.columns:
        df["LapTimeSeconds"] = df["LapTime"].apply(timedelta_to_seconds)

    required = {"Driver", "Compound", "LapTimeSeconds"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    group_cols = [c for c in ("Driver", "Stint", "Compound") if c in df.columns]
    valid = df[df["LapTimeSeconds"].notna() & (df["LapTimeSeconds"] > 0)].copy()
    if valid.empty:
        return pd.DataFrame()

    rows = []
    for keys, grp in valid.groupby(group_cols, dropna=False):
        key_dict = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        slope = None
        if "TyreLife" in grp.columns and grp["TyreLife"].notna().sum() >= 3:
            x = grp["TyreLife"].astype(float).to_numpy()
            y = grp["LapTimeSeconds"].astype(float).to_numpy()
            if np.std(x) > 0:
                slope = float(np.polyfit(x, y, 1)[0])
        rows.append({
            **key_dict,
            "Laps": int(len(grp)),
            "MeanLapSeconds": float(grp["LapTimeSeconds"].mean()),
            "BestLapSeconds": float(grp["LapTimeSeconds"].min()),
            "DegSlopeSecPerLap": slope,
        })
    return pd.DataFrame(rows)


def evaluate_linear_degradation_cv(
    df: pd.DataFrame,
    group_col: str = "EventName",
) -> Dict[str, Any]:
    """Evaluate a simple TyreLife -> LapTimeSeconds linear model with group-based split.

    Reports MAE, RMSE, and R2 on held-out groups; never treats training R2 as generalization.
    """
    needed = {"TyreLife", "LapTimeSeconds", group_col}
    if df is None or df.empty or not needed.issubset(df.columns):
        return {"error": "Missing required columns or empty dataset."}

    clean = df.dropna(subset=["TyreLife", "LapTimeSeconds", group_col])
    groups = clean[group_col].unique()
    if len(groups) < 2:
        return {"error": "Need at least 2 distinct groups for group-based validation."}

    split = max(1, int(len(groups) * 0.8))
    train_df = clean[clean[group_col].isin(groups[:split])]
    test_df = clean[clean[group_col].isin(groups[split:])]

    x_tr = train_df["TyreLife"].astype(float).to_numpy()
    y_tr = train_df["LapTimeSeconds"].astype(float).to_numpy()
    slope, intercept = np.polyfit(x_tr, y_tr, 1)

    x_te = test_df["TyreLife"].astype(float).to_numpy()
    y_te = test_df["LapTimeSeconds"].astype(float).to_numpy()
    y_pred = slope * x_te + intercept

    err = y_te - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "slope_sec_per_lap": float(slope),
    }

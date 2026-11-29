"""Observational tyre degradation calibration with explicit fuel-confounding flags."""

from __future__ import annotations

from typing import Dict, Any
import numpy as np
import pandas as pd

from src.strategy.calibration.pit_loss import classify_track_status
from src.utils.time_utils import timedelta_to_seconds


def calibrate_tyre_degradation(laps_df: pd.DataFrame, min_stint_laps: int = 5) -> Dict[str, Any]:
    """Estimate green-flag observational tyre-age slopes per compound.

    Explicitly marks fuel_corrected=False because fuel mass data is unavailable.
    """
    if laps_df is None or laps_df.empty:
        return {"fuel_corrected": False, "compounds": {}, "note": "Empty dataset."}

    df = laps_df.copy()
    if "LapTimeSeconds" not in df.columns and "LapTime" in df.columns:
        df["LapTimeSeconds"] = df["LapTime"].apply(timedelta_to_seconds)

    required = {"Driver", "Stint", "Compound", "TyreLife", "LapTimeSeconds"}
    if not required.issubset(df.columns):
        return {"fuel_corrected": False, "compounds": {}, "note": "Missing required tyre columns."}

    if "TrackStatus" in df.columns:
        df = df[df["TrackStatus"].apply(classify_track_status) == "GREEN"]
    for col in ("PitInTime", "PitOutTime"):
        if col in df.columns:
            df = df[df[col].isna()]

    df = df[df["LapTimeSeconds"].notna() & (df["LapTimeSeconds"] > 0) & df["TyreLife"].notna()]
    slopes_by_comp: Dict[str, list[float]] = {}
    for (_, _, comp), grp in df.groupby(["Driver", "Stint", "Compound"]):
        if len(grp) < min_stint_laps or grp["TyreLife"].std() == 0:
            continue
        slope = float(np.polyfit(grp["TyreLife"].astype(float), grp["LapTimeSeconds"].astype(float), 1)[0])
        slopes_by_comp.setdefault(str(comp).upper(), []).append(slope)

    out: Dict[str, Any] = {}
    for comp, vals in slopes_by_comp.items():
        arr = np.array(vals)
        out[comp] = {
            "stint_count": int(len(arr)),
            "median_slope_s_per_lap": round(float(np.median(arr)), 4),
            "mean_slope_s_per_lap": round(float(np.mean(arr)), 4),
            "std_slope_s_per_lap": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        }

    return {
        "fuel_corrected": False,
        "compounds": out,
        "note": "Observational green-flag stint slopes; confounded by fuel burn (~0.05-0.08 s/lap) and track evolution.",
    }

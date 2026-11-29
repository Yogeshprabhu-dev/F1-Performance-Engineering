"""Data-driven pit-loss calibration distinguishing pit-lane transit from total race-time loss."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.utils.time_utils import timedelta_to_seconds

BASELINE_PIT_LOSS_S = 22.0
BASELINE_SC_FACTOR = 0.55
BASELINE_VSC_FACTOR = 0.70


def classify_track_status(status_val: Any) -> str:
    """Classify FastF1 TrackStatus code string into GREEN, SC, VSC, RED, or OTHER."""
    if status_val is None or pd.isna(status_val):
        return "OTHER"
    s = str(status_val)
    if "5" in s:
        return "RED"
    if "4" in s:
        return "SC"
    if "6" in s or "7" in s:
        return "VSC"
    if set(s).issubset({"1", "2"}):
        return "GREEN"
    return "OTHER"


def extract_pit_events(laps_df: pd.DataFrame, event_name: str = "") -> pd.DataFrame:
    """Extract valid pit-stop pairs (in-lap + out-lap) with transit time and total race-time loss."""
    if laps_df is None or laps_df.empty:
        return pd.DataFrame()

    df = laps_df.copy()
    if "LapTimeSeconds" not in df.columns and "LapTime" in df.columns:
        df["LapTimeSeconds"] = df["LapTime"].apply(timedelta_to_seconds)
    for col in ("PitInTime", "PitOutTime"):
        if col in df.columns:
            df[f"{col}_s"] = df[col].apply(timedelta_to_seconds)
        else:
            df[f"{col}_s"] = np.nan

    rows: List[Dict[str, Any]] = []
    for drv, grp in df.groupby("Driver"):
        grp = grp.sort_values("LapNumber").reset_index(drop=True)
        clean = grp[
            grp["LapTimeSeconds"].notna()
            & (grp["LapTimeSeconds"] > 0)
            & grp["PitInTime_s"].isna()
            & grp["PitOutTime_s"].isna()
        ]
        if len(clean) < 5:
            continue
        ref_lap = float(clean["LapTimeSeconds"].median())

        for i in range(len(grp) - 1):
            in_row = grp.iloc[i]
            out_row = grp.iloc[i + 1]
            if pd.isna(in_row["PitInTime_s"]) or pd.isna(out_row["PitOutTime_s"]):
                continue
            if int(out_row["LapNumber"]) != int(in_row["LapNumber"]) + 1:
                continue
            in_t = in_row["LapTimeSeconds"]
            out_t = out_row["LapTimeSeconds"]
            if pd.isna(in_t) or pd.isna(out_t):
                continue

            transit = float(out_row["PitOutTime_s"] - in_row["PitInTime_s"])
            total_loss = float((in_t + out_t) - 2.0 * ref_lap)
            if not (10.0 <= transit <= 45.0) or not (5.0 <= total_loss <= 50.0):
                continue

            cond_in = classify_track_status(in_row.get("TrackStatus"))
            cond_out = classify_track_status(out_row.get("TrackStatus"))
            cond = "SC" if ("SC" in (cond_in, cond_out)) else ("VSC" if ("VSC" in (cond_in, cond_out)) else ("GREEN" if cond_in == "GREEN" and cond_out == "GREEN" else "OTHER"))

            rows.append({
                "EventName": event_name,
                "Driver": drv,
                "PitLap": int(in_row["LapNumber"]),
                "Condition": cond,
                "PitTransit_s": round(transit, 3),
                "TotalPitLoss_s": round(total_loss, 3),
                "RefCleanLap_s": round(ref_lap, 3),
            })
    return pd.DataFrame(rows)


def summarize_pit_loss(pit_df: pd.DataFrame, min_samples: int = 5) -> Dict[str, Any]:
    """Summarize calibrated pit-loss statistics by condition with fallback to baseline."""
    if pit_df is None or pit_df.empty:
        return {"fallback_used": True, "baseline_pit_loss_s": BASELINE_PIT_LOSS_S, "by_condition": {}}

    by_cond: Dict[str, Any] = {}
    for cond, grp in pit_df.groupby("Condition"):
        vals = grp["TotalPitLoss_s"].dropna().to_numpy()
        n = len(vals)
        med = float(np.median(vals))
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        q25, q75 = np.percentile(vals, [25, 75]) if n > 0 else (med, med)
        se = std / np.sqrt(n) if n > 1 else 0.0
        by_cond[str(cond)] = {
            "count": int(n),
            "median_s": round(med, 3),
            "mean_s": round(mean, 3),
            "std_s": round(std, 3),
            "iqr_s": round(float(q75 - q25), 3),
            "ci95_low_s": round(mean - 1.96 * se, 3),
            "ci95_high_s": round(mean + 1.96 * se, 3),
            "adequate_samples": n >= min_samples,
        }

    green_med = by_cond.get("GREEN", {}).get("median_s")
    sc_med = by_cond.get("SC", {}).get("median_s")
    vsc_med = by_cond.get("VSC", {}).get("median_s")
    return {
        "fallback_used": not by_cond.get("GREEN", {}).get("adequate_samples", False),
        "baseline_pit_loss_s": BASELINE_PIT_LOSS_S,
        "calibrated_green_pit_loss_s": green_med if (green_med and by_cond["GREEN"]["adequate_samples"]) else BASELINE_PIT_LOSS_S,
        "observed_sc_factor": round(sc_med / green_med, 3) if (green_med and sc_med and by_cond.get("SC", {}).get("adequate_samples", False)) else None,
        "observed_vsc_factor": round(vsc_med / green_med, 3) if (green_med and vsc_med and by_cond.get("VSC", {}).get("adequate_samples", False)) else None,
        "by_condition": by_cond,
    }

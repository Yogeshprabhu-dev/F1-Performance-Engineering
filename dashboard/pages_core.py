"""Core analytical helpers for Lap Comparison, Driver Comparison, and Telemetry."""

from __future__ import annotations

from typing import Dict, Any, Optional
import pandas as pd

from src.analysis.driver_comparison import compare_drivers
from src.engineering.telemetry_pipeline import align_telemetry_by_distance


def compute_lap_comparison(
    laps_df: pd.DataFrame,
    driver_a: str,
    driver_b: str,
    lap_a: Optional[int] = None,
    lap_b: Optional[int] = None,
) -> Dict[str, Any]:
    """Compare two drivers' best/average laps and selected laps in the same session."""
    if laps_df.empty:
        return {"error": "No lap data available."}

    df_a = laps_df[laps_df["Driver"] == driver_a].copy()
    df_b = laps_df[laps_df["Driver"] == driver_b].copy()
    valid_a = df_a[df_a["LapTimeSeconds"].notna() & (df_a["LapTimeSeconds"] > 0)]
    valid_b = df_b[df_b["LapTimeSeconds"].notna() & (df_b["LapTimeSeconds"] > 0)]

    summary = compare_drivers(laps_df, drivers=[driver_a, driver_b], valid_only=True)

    sel_a = df_a[df_a["LapNumber"] == lap_a].iloc[0].to_dict() if lap_a and not df_a[df_a["LapNumber"] == lap_a].empty else None
    sel_b = df_b[df_b["LapNumber"] == lap_b].iloc[0].to_dict() if lap_b and not df_b[df_b["LapNumber"] == lap_b].empty else None

    delta_s = None
    if sel_a and sel_b and sel_a.get("LapTimeSeconds") and sel_b.get("LapTimeSeconds"):
        delta_s = float(sel_a["LapTimeSeconds"] - sel_b["LapTimeSeconds"])

    return {
        "summary": summary,
        "valid_a": valid_a,
        "valid_b": valid_b,
        "excluded_a": len(df_a) - len(valid_a),
        "excluded_b": len(df_b) - len(valid_b),
        "selected_a": sel_a,
        "selected_b": sel_b,
        "selected_delta_s": delta_s,
    }


def prepare_telemetry_comparison(
    car_a: pd.DataFrame,
    car_b: Optional[pd.DataFrame] = None,
    distance_step_m: float = 5.0,
) -> Dict[str, pd.DataFrame]:
    """Align telemetry for one or two drivers onto a common distance grid."""
    aligned_a = align_telemetry_by_distance(car_a, distance_step_m=distance_step_m)
    aligned_b = align_telemetry_by_distance(car_b, distance_step_m=distance_step_m) if car_b is not None and not car_b.empty else pd.DataFrame()
    return {"driver_a": aligned_a, "driver_b": aligned_b}

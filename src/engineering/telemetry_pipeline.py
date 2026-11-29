"""Reusable telemetry alignment, distance computation, and track-map preparation."""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd


def ensure_distance_column(tel_df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a numeric Distance (m) column exists, computing it from Speed & Time if needed."""
    if tel_df is None or tel_df.empty:
        return pd.DataFrame()
    df = tel_df.copy()
    if "Distance" in df.columns and df["Distance"].notna().any():
        return df

    time_col = "Time" if "Time" in df.columns else ("SessionTime" if "SessionTime" in df.columns else None)
    if time_col is None or "Speed" not in df.columns:
        return df

    t_sec = pd.to_timedelta(df[time_col], errors="coerce").dt.total_seconds()
    df["_t_sec"] = t_sec
    df = df.dropna(subset=["_t_sec", "Speed"]).sort_values("_t_sec").reset_index(drop=True)
    if df.empty:
        return df
    dt = df["_t_sec"].diff().fillna(0.0).clip(lower=0.0)
    v_ms = df["Speed"].astype(float) / 3.6
    df["Distance"] = (v_ms * dt).cumsum()
    return df.drop(columns=["_t_sec"])


def align_telemetry_by_distance(
    tel_df: pd.DataFrame,
    distance_step_m: float = 5.0,
    max_gap_m: float = 50.0,
) -> pd.DataFrame:
    """Align telemetry onto a uniform distance grid without fabricating across large gaps."""
    df = ensure_distance_column(tel_df)
    if df.empty or "Distance" not in df.columns:
        return pd.DataFrame()

    df = df.dropna(subset=["Distance"]).sort_values("Distance").drop_duplicates("Distance")
    if df.empty:
        return pd.DataFrame()

    d_min, d_max = float(df["Distance"].min()), float(df["Distance"].max())
    if d_max <= d_min:
        return pd.DataFrame()

    grid = np.arange(d_min, d_max + distance_step_m * 0.5, distance_step_m)
    raw_d = df["Distance"].to_numpy()
    idx = np.searchsorted(raw_d, grid)
    left_d = np.where(idx > 0, raw_d[np.clip(idx - 1, 0, len(raw_d) - 1)], raw_d[0])
    right_d = np.where(idx < len(raw_d), raw_d[np.clip(idx, 0, len(raw_d) - 1)], raw_d[-1])
    nearest_gap = np.minimum(np.abs(grid - left_d), np.abs(right_d - grid))
    large_gap = nearest_gap > max_gap_m

    out = pd.DataFrame({"Distance": grid, "is_large_gap": large_gap})
    for col in ("Speed", "Throttle", "Brake", "RPM", "nGear", "DRS", "X", "Y", "Z"):
        if col in df.columns:
            vals = np.interp(grid, raw_d, df[col].astype(float).to_numpy())
            vals[large_gap] = np.nan
            out[col] = vals
    return out


def prepare_position_track(
    pos_df: pd.DataFrame,
    car_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Sort position telemetry chronologically, remove invalid (0,0)/NaN points, and merge Speed."""
    if pos_df is None or pos_df.empty or not {"X", "Y"}.issubset(pos_df.columns):
        return pd.DataFrame()

    df = pos_df.copy()
    df = df.dropna(subset=["X", "Y"])
    df = df[~((df["X"] == 0) & (df["Y"] == 0))]
    if df.empty:
        return pd.DataFrame()

    time_col = "Time" if "Time" in df.columns else ("SessionTime" if "SessionTime" in df.columns else None)
    if time_col:
        df["_t_sec"] = pd.to_timedelta(df[time_col], errors="coerce").dt.total_seconds()
        df = df.dropna(subset=["_t_sec"]).sort_values("_t_sec").reset_index(drop=True)

        if car_df is not None and not car_df.empty and time_col in car_df.columns:
            c = car_df.copy()
            c["_t_sec"] = pd.to_timedelta(c[time_col], errors="coerce").dt.total_seconds()
            c = c.dropna(subset=["_t_sec"]).sort_values("_t_sec")
            merge_cols = ["_t_sec"] + [col for col in ("Speed", "Throttle", "Brake", "nGear", "RPM", "DRS") if col in c.columns]
            df = pd.merge_asof(df, c[merge_cols], on="_t_sec", direction="nearest", tolerance=0.5)
        df = df.drop(columns=["_t_sec"])
    return df

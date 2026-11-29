"""Multi-driver performance comparison across all available drivers."""

from __future__ import annotations

from typing import Iterable, Optional
import pandas as pd
from src.utils.time_utils import timedelta_to_seconds


def compare_drivers(
    laps_df: pd.DataFrame,
    drivers: Optional[Iterable[str]] = None,
    valid_only: bool = True,
) -> pd.DataFrame:
    """Compare pace, consistency, and sample coverage for any set of drivers.

    If drivers is None, analyzes every available driver in laps_df.
    """
    if laps_df is None or laps_df.empty:
        return pd.DataFrame()

    df = laps_df.copy()
    if "LapTimeSeconds" not in df.columns and "LapTime" in df.columns:
        df["LapTimeSeconds"] = df["LapTime"].apply(timedelta_to_seconds)

    if drivers is not None:
        driver_list = list(drivers)
        df = df[df["Driver"].isin(driver_list)]

    if df.empty:
        return pd.DataFrame()

    rows = []
    for drv, grp in df.groupby("Driver", sort=True):
        total_laps = len(grp)
        valid = grp[grp["LapTimeSeconds"].notna() & (grp["LapTimeSeconds"] > 0)]
        target = valid if valid_only else grp
        times = target["LapTimeSeconds"].dropna()

        row = {
            "Driver": drv,
            "TotalLaps": int(total_laps),
            "ValidLaps": int(len(valid)),
            "MissingLapTimes": int(total_laps - len(valid)),
            "BestLapSeconds": float(times.min()) if not times.empty else None,
            "MeanLapSeconds": float(times.mean()) if not times.empty else None,
            "MedianLapSeconds": float(times.median()) if not times.empty else None,
            "StdLapSeconds": float(times.std(ddof=1)) if len(times) > 1 else None,
        }
        for s_col in ("Sector1Time", "Sector2Time", "Sector3Time"):
            if s_col in grp.columns:
                sec_s = grp[s_col].apply(timedelta_to_seconds).dropna()
                row[f"Best{s_col}Seconds"] = float(sec_s.min()) if not sec_s.empty else None
        rows.append(row)

    out = pd.DataFrame(rows)
    if "BestLapSeconds" in out.columns and out["BestLapSeconds"].notna().any():
        fastest = out["BestLapSeconds"].min()
        out["GapToBestSeconds"] = out["BestLapSeconds"] - fastest
        out = out.sort_values("BestLapSeconds", na_position="last").reset_index(drop=True)
    return out

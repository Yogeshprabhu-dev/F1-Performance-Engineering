"""Non-destructive lap data cleaning and flagging utilities."""

from __future__ import annotations

import pandas as pd
from src.utils.time_utils import timedelta_to_seconds


def flag_lap_records(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of laps with explicit quality flags; never silently drops rows."""
    out = df.copy()
    if "LapTime" in out.columns and "LapTimeSeconds" not in out.columns:
        out["LapTimeSeconds"] = out["LapTime"].apply(timedelta_to_seconds)
    out["is_valid_lap_time"] = out["LapTimeSeconds"].notna() & (out["LapTimeSeconds"] > 0) if "LapTimeSeconds" in out.columns else False
    out["is_pit_lap"] = False
    for col in ("PitInTime", "PitOutTime"):
        if col in out.columns:
            out["is_pit_lap"] = out["is_pit_lap"] | out[col].notna()
    return out

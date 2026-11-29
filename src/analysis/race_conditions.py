"""Race-condition and interruption timeline utilities.

Preserves all sector records; marks missing UTC boundaries as TIMESTAMP_UNAVAILABLE
without fabricating timestamps.
"""

from __future__ import annotations

import pandas as pd

TIMESTAMP_UNAVAILABLE = "TIMESTAMP_UNAVAILABLE"


def classify_sector_timestamps(
    sectors_df: pd.DataFrame,
    start_col: str = "sector_start_utc",
    end_col: str = "sector_end_utc",
) -> pd.DataFrame:
    """Annotate sectors with timestamp availability without dropping incomplete records."""
    if sectors_df is None or sectors_df.empty:
        return pd.DataFrame()

    out = sectors_df.copy()
    has_start = out[start_col].notna() if start_col in out.columns else pd.Series(False, index=out.index)
    has_end = out[end_col].notna() if end_col in out.columns else pd.Series(False, index=out.index)
    out["timestamp_status"] = "VALID"
    out.loc[~(has_start & has_end), "timestamp_status"] = TIMESTAMP_UNAVAILABLE
    out["can_match_race_control"] = has_start & has_end
    return out

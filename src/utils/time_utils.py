"""Time and UTC conversion utilities for F1 Performance Engineering."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional
import pandas as pd


def to_utc_timestamp(value: Any) -> Optional[pd.Timestamp]:
    """Convert a timestamp-like value to a timezone-aware UTC pandas Timestamp.

    Returns None for missing/NaT/unparseable values without fabricating data.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    ts = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(ts):
        return None
    return ts


def timedelta_to_seconds(value: Any) -> Optional[float]:
    """Convert a timedelta-like or numeric value to float seconds, or None if missing."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return None if pd.isna(value) else float(value)
    td = pd.to_timedelta(value, errors="coerce")
    if pd.isna(td):
        return None
    return float(td.total_seconds())


def format_lap_time(seconds: Optional[float]) -> str:
    """Format lap time in seconds as M:SS.mmm, or 'N/A' if missing."""
    if seconds is None or pd.isna(seconds) or seconds < 0:
        return "N/A"
    minutes = int(seconds // 60)
    rem = seconds - minutes * 60
    return f"{minutes}:{rem:06.3f}"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()

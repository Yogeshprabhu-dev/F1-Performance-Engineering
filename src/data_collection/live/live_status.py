"""Live-timing status, mode management, and historical fallback."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional
from src.utils.time_utils import utc_now_iso


class DataMode(str, Enum):
    LIVE = "LIVE"
    LATEST_AVAILABLE = "LATEST_AVAILABLE"
    HISTORICAL = "HISTORICAL"
    OFFLINE_CACHE = "OFFLINE_CACHE"


@dataclass
class DataSourceStatus:
    """Explicit data-source and freshness metadata for UI and pipelines."""

    mode: DataMode
    source_name: str
    is_live: bool
    last_updated_utc: str
    stale: bool
    note: str


def resolve_data_mode(
    live_stream_active: bool = False,
    cache_available: bool = True,
    requested_historical: bool = False,
    stale_after_seconds: Optional[int] = None,
) -> DataSourceStatus:
    """Resolve the active data mode without ever mislabeling historical data as live."""
    now = utc_now_iso()
    if requested_historical:
        return DataSourceStatus(
            mode=DataMode.HISTORICAL,
            source_name="FastF1 Historical / Local Parquet",
            is_live=False,
            last_updated_utc=now,
            stale=False,
            note="Historical session selected.",
        )
    if live_stream_active:
        return DataSourceStatus(
            mode=DataMode.LIVE,
            source_name="FastF1 SignalR Live Timing",
            is_live=True,
            last_updated_utc=now,
            stale=False,
            note="Live timing stream active.",
        )
    if cache_available:
        return DataSourceStatus(
            mode=DataMode.LATEST_AVAILABLE,
            source_name="Local Validated Dataset (2024-2025)",
            is_live=False,
            last_updated_utc=now,
            stale=True,
            note="Live timing unavailable; serving latest validated historical dataset.",
        )
    return DataSourceStatus(
        mode=DataMode.OFFLINE_CACHE,
        source_name="Offline Cache",
        is_live=False,
        last_updated_utc=now,
        stale=True,
        note="Offline mode; no live connection.",
    )

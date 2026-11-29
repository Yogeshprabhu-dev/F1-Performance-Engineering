"""Shared data-loading helpers for the F1 Performance Engineering dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
import pandas as pd

from src.utils.time_utils import timedelta_to_seconds

MANIFEST_PATH = Path("data/manifests/season_collection_manifest.csv")


def load_manifest() -> pd.DataFrame:
    """Load the 2024-2025 season collection manifest."""
    if not MANIFEST_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(MANIFEST_PATH)


def load_session_laps(laps_file: str | Path) -> pd.DataFrame:
    """Load a session's lap_timing.csv and add numeric LapTimeSeconds & sector seconds."""
    path = Path(laps_file)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "LapTime" in df.columns and "LapTimeSeconds" not in df.columns:
        df["LapTimeSeconds"] = df["LapTime"].apply(timedelta_to_seconds)
    for col in ("Sector1Time", "Sector2Time", "Sector3Time"):
        sec_col = f"{col}Seconds"
        if col in df.columns and sec_col not in df.columns:
            df[sec_col] = df[col].apply(timedelta_to_seconds)
    return df


def find_telemetry_paths(laps_file: str | Path, driver: str) -> Tuple[Optional[Path], Optional[Path]]:
    """Locate car and position telemetry CSVs for a driver in a session."""
    session_dir = Path(laps_file).parent
    if session_dir.name == "collection_v2":
        session_dir = session_dir.parent
    tel_root = session_dir / "telemetry_all_drivers"
    dist_path = tel_root / "car" / f"{driver}_car_data_distance.csv"
    car_path = dist_path if dist_path.exists() else (tel_root / "car" / f"{driver}_car_data.csv")
    pos_path = tel_root / "position" / f"{driver}_position_data.csv"
    return (car_path if car_path.exists() else None, pos_path if pos_path.exists() else None)

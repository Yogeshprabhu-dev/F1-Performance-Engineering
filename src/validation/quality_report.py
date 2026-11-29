"""Data quality reporting utilities."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def summarize_manifest(manifest_path: str | Path = "data/manifests/season_collection_manifest.csv") -> dict:
    """Summarize session and lap counts from the season collection manifest."""
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    df = pd.read_csv(path)
    by_season = (
        df.groupby("season")["lap_records"]
        .agg(["count", "sum"])
        .rename(columns={"count": "sessions", "sum": "lap_records"})
        .to_dict(orient="index")
    )
    return {
        "total_sessions": int(len(df)),
        "total_lap_records": int(df["lap_records"].fillna(0).sum()),
        "status_counts": df["status"].value_counts().to_dict(),
        "by_season": {int(k): {"sessions": int(v["sessions"]), "lap_records": int(v["lap_records"])} for k, v in by_season.items()},
    }

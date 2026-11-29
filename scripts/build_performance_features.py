from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["season", "round", "event", "session", "Driver"]


def timedelta_seconds(series: pd.Series) -> pd.Series:
    """Convert FastF1 time-like values to seconds without changing source data."""
    return pd.to_timedelta(series, errors="coerce").dt.total_seconds()


def numeric_or_nan(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(float("nan"), index=df.index)
    return pd.to_numeric(df[column], errors="coerce")


def save_pair(df: pd.DataFrame, folder: Path, stem: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / f"{stem}.csv"
    parquet_path = folder / f"{stem}.parquet"
    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)
    print(f"CSV: {csv_path}")
    print(f"Parquet: {parquet_path}")


def build_features(all_laps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required = ["season", "round", "session", "Driver", "LapNumber",
                "lap_time_seconds", "standard_lap_eligible"]
    missing = [c for c in required if c not in all_laps.columns]
    if missing:
        raise ValueError(f"all_laps is missing required columns: {missing}")

    eligible_mask = all_laps["standard_lap_eligible"].fillna(False).astype(bool)
    laps = all_laps.loc[eligible_mask].copy()

    laps["lap_time_seconds"] = pd.to_numeric(laps["lap_time_seconds"], errors="coerce")
    laps = laps[laps["lap_time_seconds"].notna() & (laps["lap_time_seconds"] > 0)].copy()

    # Parse sector timing columns. Keep original source columns unchanged.
    for sector in ["Sector1Time", "Sector2Time", "Sector3Time"]:
        if sector in laps.columns:
            laps[f"{sector.lower()}_seconds"] = timedelta_seconds(laps[sector])

    sector_seconds = [
        c for c in ["sector1time_seconds", "sector2time_seconds", "sector3time_seconds"]
        if c in laps.columns
    ]
    if len(sector_seconds) == 3:
        laps["sector_total_seconds"] = laps[sector_seconds].sum(axis=1, min_count=3)
        laps["sector_sum_difference_s"] = (
            laps["lap_time_seconds"] - laps["sector_total_seconds"]
        )

    # Speed trap and tyre fields.
    for col in ["SpeedI1", "SpeedI2", "SpeedFL", "SpeedST", "TyreLife",
                "LapNumber", "Stint", "Position"]:
        if col in laps.columns:
            laps[f"{col.lower()}_numeric"] = numeric_or_nan(laps, col)

    # Session and driver baselines. These are descriptive comparisons, not model targets.
    session_keys = ["season", "round", "session"]
    driver_keys = session_keys + ["Driver"]

    laps["session_best_lap_seconds"] = laps.groupby(session_keys)["lap_time_seconds"].transform("min")
    laps["delta_to_session_best_s"] = (
        laps["lap_time_seconds"] - laps["session_best_lap_seconds"]
    )
    laps["driver_session_best_seconds"] = (
        laps.groupby(driver_keys)["lap_time_seconds"].transform("min")
    )
    laps["delta_to_driver_best_s"] = (
        laps["lap_time_seconds"] - laps["driver_session_best_seconds"]
    )

    # Within-driver sequential pace features. Shift first to avoid using the current lap.
    sort_cols = driver_keys + ["LapNumber"]
    laps = laps.sort_values(sort_cols, kind="stable").reset_index(drop=True)
    grouped = laps.groupby(driver_keys, sort=False)["lap_time_seconds"]
    laps["previous_lap_time_seconds"] = grouped.shift(1)
    laps["lap_delta_from_previous_s"] = (
        laps["lap_time_seconds"] - laps["previous_lap_time_seconds"]
    )
    laps["previous_3_lap_mean_seconds"] = grouped.transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=2).mean()
    )

    # Stint-relative lap index, useful when comparing tyre performance.
    if "Stint" in laps.columns:
        stint_keys = driver_keys + ["Stint"]
        laps["stint_lap_index"] = (
            laps.groupby(stint_keys, dropna=False).cumcount() + 1
        )
    else:
        laps["stint_lap_index"] = pd.NA

    # Aggregate only eligible laps. Keep session context to avoid mixing tracks/sessions.
    aggregation = {
        "eligible_lap_count": ("lap_time_seconds", "count"),
        "best_lap_seconds": ("lap_time_seconds", "min"),
        "median_lap_seconds": ("lap_time_seconds", "median"),
        "mean_lap_seconds": ("lap_time_seconds", "mean"),
        "lap_time_std_seconds": ("lap_time_seconds", "std"),
        "mean_delta_to_session_best_s": ("delta_to_session_best_s", "mean"),
    }
    for col, output in [
        ("sector1time_seconds", "mean_sector1_seconds"),
        ("sector2time_seconds", "mean_sector2_seconds"),
        ("sector3time_seconds", "mean_sector3_seconds"),
        ("SpeedI1_numeric", "mean_speed_i1"),
        ("SpeedI2_numeric", "mean_speed_i2"),
        ("SpeedFL_numeric", "mean_speed_fl"),
        ("SpeedST_numeric", "mean_speed_st"),
        ("tyrelife_numeric", "mean_tyre_life"),
    ]:
        if col in laps.columns:
            aggregation[output] = (col, "mean")

    performance = (
        laps.groupby(driver_keys + (["Team"] if "Team" in laps.columns else []), dropna=False)
        .agg(**aggregation)
        .reset_index()
    )

    # Tyre-stint summary is separate from driver/session pace summary.
    stint_columns = driver_keys + (["Team"] if "Team" in laps.columns else [])
    for optional in ["Stint", "Compound"]:
        if optional in laps.columns:
            stint_columns.append(optional)

    stint_agg = {
        "eligible_lap_count": ("lap_time_seconds", "count"),
        "best_lap_seconds": ("lap_time_seconds", "min"),
        "median_lap_seconds": ("lap_time_seconds", "median"),
        "mean_lap_seconds": ("lap_time_seconds", "mean"),
        "lap_time_std_seconds": ("lap_time_seconds", "std"),
    }
    if "tyrelife_numeric" in laps.columns:
        stint_agg["min_tyre_life"] = ("tyrelife_numeric", "min")
        stint_agg["max_tyre_life"] = ("tyrelife_numeric", "max")
    if "stint_lap_index" in laps.columns:
        stint_agg["stint_lap_index_max"] = ("stint_lap_index", "max")

    stints = (
        laps.groupby(stint_columns, dropna=False)
        .agg(**stint_agg)
        .reset_index()
    )

    return laps, performance, stints


def main():
    parser = argparse.ArgumentParser(
        description="Create descriptive lap, driver-session and tyre-stint features."
    )
    parser.add_argument("--season", type=int, default=2024)
    args = parser.parse_args()

    season_dir = ROOT / "data" / "processed" / str(args.season)
    source = season_dir / "laps" / "all_laps.parquet"
    if not source.exists():
        raise FileNotFoundError(f"Analysis-ready Parquet file not found: {source}")

    all_laps = pd.read_parquet(source)
    lap_features, driver_features, stint_features = build_features(all_laps)

    save_pair(lap_features, season_dir / "features", "lap_performance_features")
    save_pair(driver_features, season_dir / "features", "driver_session_features")
    save_pair(stint_features, season_dir / "features", "tyre_stint_features")

    print("\n========== FEATURE BUILD SUMMARY ==========")
    print(f"Season: {args.season}")
    print(f"Source lap records: {len(all_laps):,}")
    print(f"Eligible feature rows: {len(lap_features):,}")
    print(f"Driver-session feature rows: {len(driver_features):,}")
    print(f"Tyre-stint feature rows: {len(stint_features):,}")
    print(f"Output directory: {season_dir / 'features'}")
    print("\nNote: These are descriptive features. No predictive model has been trained.")


if __name__ == "__main__":
    main()

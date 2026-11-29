from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def compare_pair(folder: Path, stem: str):
    csv_path = folder / f"{stem}.csv"
    parquet_path = folder / f"{stem}.parquet"
    if not csv_path.exists() or not parquet_path.exists():
        raise FileNotFoundError(f"Missing CSV/Parquet pair for {stem} in {folder}")

    csv_df = pd.read_csv(csv_path, low_memory=False)
    pq_df = pd.read_parquet(parquet_path)

    schema_ok = list(csv_df.columns) == list(pq_df.columns)
    rows_ok = len(csv_df) == len(pq_df)
    keys = [
        c for c in [
            "season", "round", "session", "Driver", "LapNumber",
            "Stint", "Compound", "Team",
        ] if c in csv_df.columns and c in pq_df.columns
    ]
    key_values_ok = True
    if rows_ok and keys:
        left = csv_df[keys].fillna("<NA>").astype(str)
        right = pq_df[keys].fillna("<NA>").astype(str)
        key_values_ok = left.equals(right)

    print(f"\n{stem}:")
    print(f"  CSV rows: {len(csv_df):,}")
    print(f"  Parquet rows: {len(pq_df):,}")
    print(f"  Schema/order match: {schema_ok}")
    print(f"  Row counts match: {rows_ok}")
    print(f"  Key values match: {key_values_ok}")
    return pq_df, schema_ok and rows_ok and key_values_ok


def duplicate_count(df: pd.DataFrame, keys: list[str]) -> int:
    present = [c for c in keys if c in df.columns]
    if len(present) != len(keys):
        print(f"  Duplicate check skipped; missing key columns from {keys}")
        return -1
    return int(df.duplicated(present, keep=False).sum())


def main():
    parser = argparse.ArgumentParser(
        description="Read-only validation for generated F1 performance feature datasets."
    )
    parser.add_argument("--season", type=int, default=2024)
    args = parser.parse_args()

    folder = ROOT / "data" / "processed" / str(args.season) / "features"
    lap, lap_pair_ok = compare_pair(folder, "lap_performance_features")
    driver, driver_pair_ok = compare_pair(folder, "driver_session_features")
    stint, stint_pair_ok = compare_pair(folder, "tyre_stint_features")

    print("\n========== LAP FEATURE CHECKS ==========")
    lap_keys = ["season", "round", "session", "Driver", "LapNumber"]
    lap_dupes = duplicate_count(lap, lap_keys)
    print(f"Duplicate lap feature keys: {lap_dupes:,}" if lap_dupes >= 0 else "Duplicate lap keys: unavailable")

    lap_time = pd.to_numeric(lap.get("lap_time_seconds"), errors="coerce")
    bad_lap_time = int((lap_time.isna() | (lap_time <= 0)).sum())
    print(f"Missing/non-positive lap_time_seconds: {bad_lap_time:,}")

    delta = pd.to_numeric(lap.get("delta_to_session_best_s"), errors="coerce")
    negative_delta = int((delta.dropna() < -0.001).sum())
    print(f"Negative delta to session best (< -0.001s): {negative_delta:,}")

    sector_cols = [
        "sector1time_seconds", "sector2time_seconds", "sector3time_seconds"
    ]
    sector_check_available = all(c in lap.columns for c in sector_cols)
    sector_total = None
    sector_diff = None
    if sector_check_available:
        sector_values = lap[sector_cols].apply(pd.to_numeric, errors="coerce")
        sector_total = int(sector_values.notna().all(axis=1).sum())
        sector_diff = pd.to_numeric(
            lap.loc[sector_values.notna().all(axis=1), "sector_sum_difference_s"],
            errors="coerce",
        )
        sector_diff_abs = sector_diff.abs()
        print(f"Rows with all three sector times: {sector_total:,}")
        print(
            "Sector sum difference absolute median/max: "
            f"{sector_diff_abs.median():.4f}s / {sector_diff_abs.max():.4f}s"
            if len(sector_diff_abs) else "Sector sum difference: no complete rows"
        )
    else:
        print("Sector timing check unavailable; sector columns missing.")

    previous = pd.to_numeric(lap.get("lap_delta_from_previous_s"), errors="coerce")
    prev_count = int(previous.notna().sum())
    print(f"Rows with previous-lap delta: {prev_count:,}")

    print("\n========== DRIVER SESSION CHECKS ==========")
    driver_dupes = duplicate_count(
        driver, ["season", "round", "session", "Driver"]
    )
    print(f"Duplicate driver-session keys: {driver_dupes:,}" if driver_dupes >= 0 else "Duplicate driver-session keys: unavailable")
    if "eligible_lap_count" in driver.columns:
        bad_counts = int((pd.to_numeric(driver["eligible_lap_count"], errors="coerce") <= 0).sum())
    else:
        bad_counts = -1
    print(f"Driver-session rows with non-positive eligible lap count: {bad_counts:,}" if bad_counts >= 0 else "Eligible lap count check unavailable")

    print("\n========== TYRE STINT CHECKS ==========")
    stint_keys = ["season", "round", "session", "Driver"]
    for col in ["Stint", "Compound"]:
        if col in stint.columns:
            stint_keys.append(col)
    stint_dupes = duplicate_count(stint, stint_keys)
    print(f"Duplicate tyre-stint keys: {stint_dupes:,}" if stint_dupes >= 0 else "Duplicate tyre-stint keys: unavailable")
    if "eligible_lap_count" in stint.columns:
        bad_stint_counts = int((pd.to_numeric(stint["eligible_lap_count"], errors="coerce") <= 0).sum())
    else:
        bad_stint_counts = -1
    print(f"Tyre-stint rows with non-positive eligible lap count: {bad_stint_counts:,}" if bad_stint_counts >= 0 else "Tyre-stint lap count check unavailable")

    checks = {
        "CSV/Parquet parity": lap_pair_ok and driver_pair_ok and stint_pair_ok,
        "Unique lap feature keys": lap_dupes == 0,
        "Positive lap times": bad_lap_time == 0,
        "No lap faster than session best": negative_delta == 0,
        "Unique driver-session keys": driver_dupes == 0,
        "Positive driver-session lap counts": bad_counts == 0,
        "Unique tyre-stint keys": stint_dupes == 0,
        "Positive tyre-stint lap counts": bad_stint_counts == 0,
    }

    print("\n========== VALIDATION SUMMARY ==========")
    for label, passed in checks.items():
        print(f"{'PASS' if passed else 'REVIEW'}: {label}")

    if not all(checks.values()):
        print("\nOne or more checks need review. Do not modify source datasets yet.")
        sys.exit(2)

    print("\nAll automated feature-dataset checks passed.")
    print("Sector timing statistics above are diagnostic; small rounding differences can be normal.")


if __name__ == "__main__":
    main()

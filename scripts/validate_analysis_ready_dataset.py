from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def read_pair(base: Path, name: str):
    csv_path = base / f"{name}.csv"
    parquet_path = base / f"{name}.parquet"

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing Parquet: {parquet_path}")

    csv_df = pd.read_csv(csv_path, low_memory=False)
    parquet_df = pd.read_parquet(parquet_path)

    same_columns = list(csv_df.columns) == list(parquet_df.columns)
    same_rows = len(csv_df) == len(parquet_df)

    # Compare normalized values for key fields when present. This avoids false
    # mismatches caused only by CSV/Parquet dtype inference.
    key_candidates = [
        "season", "round", "session", "Driver", "driver",
        "LapNumber", "lap_number", "quality_result",
    ]
    shared_keys = [c for c in key_candidates if c in csv_df.columns and c in parquet_df.columns]
    key_values_match = True
    if same_rows and shared_keys:
        left = csv_df[shared_keys].fillna("<NA>").astype(str)
        right = parquet_df[shared_keys].fillna("<NA>").astype(str)
        key_values_match = left.equals(right)

    print(f"\n{name}:")
    print(f"  CSV rows: {len(csv_df):,}")
    print(f"  Parquet rows: {len(parquet_df):,}")
    print(f"  Column order/schema match: {same_columns}")
    print(f"  Row counts match: {same_rows}")
    print(f"  Key-field values match: {key_values_match}")
    return csv_df, {
        "same_columns": same_columns,
        "same_rows": same_rows,
        "key_values_match": key_values_match,
    }


def first_existing(df: pd.DataFrame, names: list[str]):
    return next((name for name in names if name in df.columns), None)


def main():
    parser = argparse.ArgumentParser(
        description="Validate CSV/Parquet analysis-ready datasets for one F1 season."
    )
    parser.add_argument("--season", type=int, default=2024)
    args = parser.parse_args()

    base = ROOT / "data" / "processed" / str(args.season)
    if not base.exists():
        raise FileNotFoundError(f"Season output directory not found: {base}")

    datasets = {
        "all_laps": base / "laps",
        "driver_performance": base / "driver_performance",
        "telemetry_index": base / "telemetry",
        "analysis_eligibility": base / "quality",
    }

    loaded = {}
    pair_checks = {}
    for name, folder in datasets.items():
        loaded[name], pair_checks[name] = read_pair(folder, name)

    laps = loaded["all_laps"]
    print("\n========== LAP DATASET CHECKS ==========")
    print(f"Columns: {len(laps.columns)}")
    print(f"Rows: {len(laps):,}")

    # Identify likely canonical key columns, supporting the builder's naming.
    driver_col = first_existing(laps, ["Driver", "driver"])
    lap_col = first_existing(laps, ["LapNumber", "lap_number"])
    session_col = first_existing(laps, ["session", "session_name", "Session"])
    round_col = first_existing(laps, ["round"])
    season_col = first_existing(laps, ["season"])

    key_cols = [c for c in [season_col, round_col, session_col, driver_col, lap_col] if c]
    if len(key_cols) >= 4:
        duplicate_count = int(laps.duplicated(key_cols, keep=False).sum())
        print(f"Duplicate lap rows using {key_cols}: {duplicate_count:,}")
    else:
        duplicate_count = None
        print("Duplicate lap check: SKIPPED (could not identify enough key columns)")

    required_identifier_cols = [c for c in [season_col, round_col, session_col, driver_col, lap_col] if c]
    missing_identifier_counts = {
        c: int(laps[c].isna().sum()) for c in required_identifier_cols
    }
    print("Missing identifier values:")
    for col, count in missing_identifier_counts.items():
        print(f"  {col}: {count:,}")

    lap_seconds_col = first_existing(laps, ["lap_time_seconds"])
    if lap_seconds_col:
        missing_lap_times = int(laps[lap_seconds_col].isna().sum())
        nonpositive_lap_times = int((laps[lap_seconds_col].dropna() <= 0).sum())
        print(f"Missing lap times: {missing_lap_times:,}")
        print(f"Non-positive lap times: {nonpositive_lap_times:,}")
    else:
        missing_lap_times = nonpositive_lap_times = None
        print("Lap-time check: SKIPPED (lap_time_seconds not found)")

    eligible_col = first_existing(laps, ["standard_lap_eligible"])
    if eligible_col:
        eligible = laps[eligible_col].fillna(False).astype(bool)
        print(f"Standard-lap eligible rows: {int(eligible.sum()):,}")
        if lap_seconds_col:
            bad_eligible_time = int((eligible & (
                laps[lap_seconds_col].isna() | (laps[lap_seconds_col] <= 0)
            )).sum())
            print(f"Eligible rows with missing/non-positive lap time: {bad_eligible_time:,}")
        else:
            bad_eligible_time = None
    else:
        bad_eligible_time = None
        print("Eligibility check: SKIPPED (standard_lap_eligible not found)")

    quality_found_col = first_existing(laps, ["quality_record_found"])
    if quality_found_col:
        missing_quality = int((~laps[quality_found_col].fillna(False).astype(bool)).sum())
        print(f"Rows without matched quality record: {missing_quality:,}")
    else:
        missing_quality = None
        print("Quality join check: SKIPPED (quality_record_found not found)")

    # Stream eligibility is reported independently; it is not expected to equal
    # standard-lap eligibility because it is session/driver telemetry quality.
    stream_cols = [
        c for c in [
            "car_stream_eligible", "position_stream_eligible",
            "distance_stream_eligible",
        ] if c in laps.columns
    ]
    for col in stream_cols:
        print(f"{col}: {int(laps[col].fillna(False).astype(bool).sum()):,}")

    print("\n========== IDENTIFIER / DUPLICATE CHECKS ==========")
    for dataset_name in ["driver_performance", "telemetry_index", "analysis_eligibility"]:
        df = loaded[dataset_name]
        print(f"{dataset_name}: {len(df):,} rows")
        cols = [c for c in ["season", "round", "session", "driver", "Driver"] if c in df.columns]
        if cols:
            missing = {c: int(df[c].isna().sum()) for c in cols}
            print(f"  Missing identifiers: {missing}")
        else:
            print("  Identifier columns not recognized; inspect schema manually.")

    print("\n========== VALIDATION SUMMARY ==========")
    pair_ok = all(
        item["same_columns"] and item["same_rows"] and item["key_values_match"]
        for item in pair_checks.values()
    )
    duplicate_ok = duplicate_count in (0, None)
    identifier_ok = all(v == 0 for v in missing_identifier_counts.values())
    lap_time_ok = (nonpositive_lap_times == 0) if nonpositive_lap_times is not None else True
    eligibility_ok = (bad_eligible_time == 0) if bad_eligible_time is not None else True
    quality_ok = (missing_quality == 0) if missing_quality is not None else True

    checks = {
        "CSV/Parquet parity": pair_ok,
        "No duplicate lap keys": duplicate_ok,
        "No missing lap identifiers": identifier_ok,
        "No non-positive eligible lap times": lap_time_ok and eligibility_ok,
        "Quality join coverage": quality_ok,
    }
    for label, passed in checks.items():
        print(f"{'PASS' if passed else 'REVIEW'}: {label}")

    if not all(checks.values()):
        print("\nSome checks need review. This does not automatically mean the dataset is unusable.")
        sys.exit(2)

    print("\nAll automated validation checks passed.")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
GROUP_KEYS = ["season", "round", "event", "session", "Driver", "Stint", "Compound"]


def main():
    parser = argparse.ArgumentParser(
        description="Exploratory tyre degradation analysis from validated lap features."
    )
    parser.add_argument("--season", type=int, default=2024)
    parser.add_argument("--min-laps", type=int, default=5)
    args = parser.parse_args()

    season_dir = ROOT / "data" / "processed" / str(args.season)
    source = season_dir / "features" / "lap_performance_features.parquet"
    if not source.exists():
        raise FileNotFoundError(f"Feature dataset not found: {source}")

    df = pd.read_parquet(source)
    required = GROUP_KEYS + ["lap_time_seconds", "tyrelife_numeric"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in ["lap_time_seconds", "tyrelife_numeric"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "standard_lap_eligible" in df.columns:
        df = df[df["standard_lap_eligible"].fillna(False).astype(bool)].copy()

    df = df.dropna(subset=["lap_time_seconds", "tyrelife_numeric", "Compound"])
    df = df[(df["lap_time_seconds"] > 0) & (df["tyrelife_numeric"] > 0)].copy()

    # Per-stint linear slope: change in lap time (seconds) per tyre-life lap.
    # This is descriptive and is not a causal estimate of tyre wear.
    rows = []
    for key, group in df.groupby(GROUP_KEYS, dropna=False, sort=False):
        group = group.sort_values("tyrelife_numeric")
        x = group["tyrelife_numeric"].to_numpy(dtype=float)
        y = group["lap_time_seconds"].to_numpy(dtype=float)
        count = len(group)

        if count >= 2 and np.unique(x).size >= 2:
            slope, intercept = np.polyfit(x, y, 1)
            fitted = slope * x + intercept
            residual = y - fitted
            ss_res = float(np.sum(residual ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        else:
            slope = np.nan
            intercept = np.nan
            r2 = np.nan

        record = dict(zip(GROUP_KEYS, key if isinstance(key, tuple) else (key,)))
        record.update({
            "lap_count": count,
            "tyre_life_min": float(np.min(x)),
            "tyre_life_max": float(np.max(x)),
            "lap_time_min_seconds": float(np.min(y)),
            "lap_time_median_seconds": float(np.median(y)),
            "lap_time_max_seconds": float(np.max(y)),
            "degradation_s_per_tyre_lap": float(slope) if pd.notna(slope) else np.nan,
            "linear_fit_r2": float(r2) if pd.notna(r2) else np.nan,
            "included_in_min_lap_analysis": count >= args.min_laps,
        })
        rows.append(record)

    stint_df = pd.DataFrame(rows)
    qualifying = stint_df[
        (stint_df["lap_count"] >= args.min_laps)
        & stint_df["degradation_s_per_tyre_lap"].notna()
    ].copy()

    compound_summary = (
        qualifying.groupby("Compound", dropna=False)
        .agg(
            qualifying_stints=("lap_count", "size"),
            total_laps=("lap_count", "sum"),
            median_degradation_s_per_lap=("degradation_s_per_tyre_lap", "median"),
            mean_degradation_s_per_lap=("degradation_s_per_tyre_lap", "mean"),
            median_fit_r2=("linear_fit_r2", "median"),
        )
        .reset_index()
        .sort_values("Compound")
    )

    output_dir = season_dir / "analysis" / "tyre_degradation"
    output_dir.mkdir(parents=True, exist_ok=True)

    stint_csv = output_dir / "tyre_stint_degradation_eda.csv"
    compound_csv = output_dir / "compound_degradation_eda.csv"
    summary_json = output_dir / "tyre_degradation_eda_summary.json"

    stint_df.to_csv(stint_csv, index=False)
    compound_summary.to_csv(compound_csv, index=False)

    summary = {
        "season": args.season,
        "source_rows_after_basic_filtering": int(len(df)),
        "total_stints": int(len(stint_df)),
        "stints_meeting_min_lap_threshold": int(len(qualifying)),
        "minimum_laps_per_stint": int(args.min_laps),
        "compound_counts_all_filtered_laps": {
            str(k): int(v) for k, v in df["Compound"].value_counts(dropna=False).items()
        },
        "warning": (
            "Exploratory linear association only. Lap-time changes are confounded by "
            "fuel load, traffic, track evolution, weather, driver behaviour, setup, "
            "track status and other factors. Do not interpret these slopes as causal "
            "or directly comparable across different sessions."
        ),
        "outputs": {
            "stint_csv": str(stint_csv),
            "compound_csv": str(compound_csv),
            "summary_json": str(summary_json),
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n========== TYRE DEGRADATION EDA SUMMARY ==========")
    print(f"Season: {args.season}")
    print(f"Filtered eligible lap rows: {len(df):,}")
    print(f"Unique driver tyre stints: {len(stint_df):,}")
    print(f"Stints with at least {args.min_laps} laps and calculable slope: {len(qualifying):,}")
    print("\nCompound lap counts:")
    for compound, count in df["Compound"].value_counts().items():
        print(f"  {compound}: {count:,}")
    print("\nCompound-level exploratory slopes (seconds per tyre-life lap):")
    if compound_summary.empty:
        print("  No compounds had enough qualifying stints.")
    else:
        print(compound_summary.to_string(index=False))
    print("\nOutput files:")
    print(stint_csv)
    print(compound_csv)
    print(summary_json)
    print("\nIMPORTANT: These are exploratory associations, not causal tyre degradation estimates.")


if __name__ == "__main__":
    main()

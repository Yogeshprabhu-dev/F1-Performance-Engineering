from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Diagnose tyre-stint degradation slope distributions and outliers."
    )
    parser.add_argument("--season", type=int, default=2024)
    parser.add_argument("--min-laps", type=int, default=5)
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()

    base = (
        ROOT / "data" / "processed" / str(args.season)
        / "analysis" / "tyre_degradation"
    )
    source = base / "tyre_stint_degradation_eda.csv"
    if not source.exists():
        raise FileNotFoundError(f"Missing EDA output: {source}")

    df = pd.read_csv(source)
    needed = [
        "Compound", "lap_count", "degradation_s_per_tyre_lap",
        "linear_fit_r2", "event", "session", "Driver", "Stint",
        "tyre_life_min", "tyre_life_max",
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"EDA file missing columns: {missing}")

    for col in ["lap_count", "degradation_s_per_tyre_lap", "linear_fit_r2"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    valid = df[
        (df["lap_count"] >= args.min_laps)
        & df["degradation_s_per_tyre_lap"].notna()
    ].copy()

    print("\n========== SLOPE DISTRIBUTION BY COMPOUND ==========")
    summary = (
        valid.groupby("Compound")
        .agg(
            stints=("degradation_s_per_tyre_lap", "size"),
            median=("degradation_s_per_tyre_lap", "median"),
            q10=("degradation_s_per_tyre_lap", lambda s: s.quantile(0.10)),
            q25=("degradation_s_per_tyre_lap", lambda s: s.quantile(0.25)),
            q75=("degradation_s_per_tyre_lap", lambda s: s.quantile(0.75)),
            q90=("degradation_s_per_tyre_lap", lambda s: s.quantile(0.90)),
            minimum=("degradation_s_per_tyre_lap", "min"),
            maximum=("degradation_s_per_tyre_lap", "max"),
            median_r2=("linear_fit_r2", "median"),
            low_r2_share=("linear_fit_r2", lambda s: (s < 0.30).mean()),
        )
        .reset_index()
        .sort_values("Compound")
    )
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # IQR flags are diagnostic only; they do not delete or alter records.
    outlier_frames = []
    for compound, group in valid.groupby("Compound"):
        q1 = group["degradation_s_per_tyre_lap"].quantile(0.25)
        q3 = group["degradation_s_per_tyre_lap"].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        flagged = group[
            (group["degradation_s_per_tyre_lap"] < lower)
            | (group["degradation_s_per_tyre_lap"] > upper)
        ].copy()
        flagged["iqr_lower_bound"] = lower
        flagged["iqr_upper_bound"] = upper
        outlier_frames.append(flagged)

    outliers = (
        pd.concat(outlier_frames, ignore_index=True)
        if outlier_frames else pd.DataFrame()
    )

    print("\n========== IQR OUTLIER COUNTS (DIAGNOSTIC ONLY) ==========")
    if not outliers.empty:
        print(outliers.groupby("Compound").size().to_string())
    else:
        print("No IQR outliers found.")

    # Display both steepest positive and most negative slopes, preserving context.
    context_cols = [
        "Compound", "event", "session", "Driver", "Stint",
        "lap_count", "tyre_life_min", "tyre_life_max",
        "degradation_s_per_tyre_lap", "linear_fit_r2",
    ]
    top_positive = valid.nlargest(args.top, "degradation_s_per_tyre_lap")[context_cols]
    top_negative = valid.nsmallest(args.top, "degradation_s_per_tyre_lap")[context_cols]

    output_dir = base / "diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "slope_distribution_by_compound.csv"
    outlier_path = output_dir / "slope_iqr_outliers.csv"
    positive_path = output_dir / "steepest_positive_stints.csv"
    negative_path = output_dir / "most_negative_stints.csv"

    summary.to_csv(summary_path, index=False)
    outliers.to_csv(outlier_path, index=False)
    top_positive.to_csv(positive_path, index=False)
    top_negative.to_csv(negative_path, index=False)

    print("\n========== SAVED DIAGNOSTICS ==========")
    for path in [summary_path, outlier_path, positive_path, negative_path]:
        print(path)
    print("\nIQR flags are for inspection only. No source data or EDA records were changed.")


if __name__ == "__main__":
    main()

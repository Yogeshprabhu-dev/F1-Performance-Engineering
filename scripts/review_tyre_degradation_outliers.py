from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["season", "round", "event", "session", "Driver", "Stint", "Compound"]

def main():
    parser = argparse.ArgumentParser(description="Inspect lap-level context for IQR-flagged tyre degradation stints.")
    parser.add_argument("--season", type=int, default=2024)
    parser.add_argument("--top-per-compound", type=int, default=15)
    args = parser.parse_args()

    season_dir = ROOT / "data" / "processed" / str(args.season)
    analysis_dir = season_dir / "analysis" / "tyre_degradation"
    feature_path = season_dir / "features" / "lap_performance_features.parquet"
    outlier_path = analysis_dir / "diagnostics" / "slope_iqr_outliers.csv"
    for path in [feature_path, outlier_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    laps = pd.read_parquet(feature_path)
    outliers = pd.read_csv(outlier_path, low_memory=False)
    missing_lap = [c for c in KEYS if c not in laps.columns]
    missing_outlier = [c for c in KEYS if c not in outliers.columns]
    if missing_lap or missing_outlier:
        raise ValueError(f"Missing merge keys. laps={missing_lap}, outliers={missing_outlier}")

    selected_parts = []
    for _, group in outliers.groupby("Compound", dropna=False):
        group = group.copy()
        group["degradation_s_per_tyre_lap"] = pd.to_numeric(group["degradation_s_per_tyre_lap"], errors="coerce")
        selected_parts.append(group.nlargest(args.top_per_compound, "degradation_s_per_tyre_lap"))
        selected_parts.append(group.nsmallest(args.top_per_compound, "degradation_s_per_tyre_lap"))
    selected = pd.concat(selected_parts, ignore_index=True).drop_duplicates(KEYS)
    selected["outlier_direction"] = selected["degradation_s_per_tyre_lap"].map(
        lambda x: "positive_extreme" if x >= 0 else "negative_extreme"
    )

    selected_keys = selected[KEYS + [
        "degradation_s_per_tyre_lap", "linear_fit_r2", "lap_count",
        "iqr_lower_bound", "iqr_upper_bound", "outlier_direction"
    ]]
    detail = laps.merge(selected_keys, on=KEYS, how="inner", validate="many_to_one")

    preferred = KEYS + [
        "LapNumber", "lap_time_seconds", "tyrelife_numeric", "stint_lap_index",
        "lap_delta_from_previous_s", "previous_3_lap_mean_seconds",
        "delta_to_session_best_s", "sector1time_seconds", "sector2time_seconds",
        "sector3time_seconds", "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
        "TrackStatus", "Position", "FreshTyre", "IsAccurate", "Deleted",
        "DeletedReason", "PitOutTime", "PitInTime",
        "degradation_s_per_tyre_lap", "linear_fit_r2", "lap_count",
        "iqr_lower_bound", "iqr_upper_bound", "outlier_direction"
    ]
    detail = detail[[c for c in preferred if c in detail.columns]]
    sort_cols = KEYS + (["LapNumber"] if "LapNumber" in detail.columns else [])
    detail = detail.sort_values(sort_cols, kind="stable")

    summaries = []
    for key, group in detail.groupby(KEYS, dropna=False, sort=False):
        rec = dict(zip(KEYS, key if isinstance(key, tuple) else (key,)))
        lap_time = pd.to_numeric(group["lap_time_seconds"], errors="coerce")
        tyre_life = pd.to_numeric(group["tyrelife_numeric"], errors="coerce")
        rec.update({
            "lap_count_in_detail": int(lap_time.notna().sum()),
            "lap_time_min_s": float(lap_time.min()),
            "lap_time_median_s": float(lap_time.median()),
            "lap_time_max_s": float(lap_time.max()),
            "lap_time_range_s": float(lap_time.max() - lap_time.min()),
            "tyre_life_min": float(tyre_life.min()),
            "tyre_life_max": float(tyre_life.max()),
            "degradation_s_per_tyre_lap": float(group["degradation_s_per_tyre_lap"].iloc[0]),
            "linear_fit_r2": float(group["linear_fit_r2"].iloc[0]),
            "outlier_direction": group["outlier_direction"].iloc[0],
            "track_status_values": ";".join(sorted(group["TrackStatus"].dropna().astype(str).unique())) if "TrackStatus" in group.columns else "",
        })
        summaries.append(rec)
    summary = pd.DataFrame(summaries)

    output_dir = analysis_dir / "diagnostics" / "outlier_review"
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "selected_outlier_stint_laps.csv"
    summary_path = output_dir / "selected_outlier_stint_summary.csv"
    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\\n========== OUTLIER STINT REVIEW ==========")
    print(f"Season: {args.season}")
    print(f"All IQR-flagged stints: {len(outliers):,}")
    print(f"Selected extreme stints: {len(selected):,}")
    print(f"Lap-level rows extracted: {len(detail):,}")
    print("\\nSelected stints by compound and direction:")
    print(summary.groupby(["Compound", "outlier_direction"]).size().to_string())
    display_cols = ["Compound", "event", "session", "Driver", "Stint", "lap_count_in_detail", "degradation_s_per_tyre_lap", "linear_fit_r2", "lap_time_range_s"]
    print("\\nHighest positive slopes:")
    print(summary.nlargest(10, "degradation_s_per_tyre_lap")[display_cols].to_string(index=False))
    print("\\nMost negative slopes:")
    print(summary.nsmallest(10, "degradation_s_per_tyre_lap")[display_cols].to_string(index=False))
    print("\\nSaved:")
    print(detail_path)
    print(summary_path)
    print("\\nNo records were removed or modified. IQR flags are diagnostic only.")

if __name__ == "__main__":
    main()

from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description="Print lap-by-lap details for the most extreme tyre degradation stints.")
    parser.add_argument("--season", type=int, default=2024)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    base = ROOT / "data" / "processed" / str(args.season) / "analysis" / "tyre_degradation" / "diagnostics" / "outlier_review"
    summary_path = base / "selected_outlier_stint_summary.csv"
    detail_path = base / "selected_outlier_stint_laps.csv"
    for path in [summary_path, detail_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing diagnostic report: {path}")

    summary = pd.read_csv(summary_path)
    detail = pd.read_csv(detail_path, low_memory=False)
    summary["degradation_s_per_tyre_lap"] = pd.to_numeric(summary["degradation_s_per_tyre_lap"], errors="coerce")

    positive = summary.nlargest(args.top, "degradation_s_per_tyre_lap")
    negative = summary.nsmallest(args.top, "degradation_s_per_tyre_lap")
    chosen = pd.concat([positive, negative]).drop_duplicates(
        ["season", "round", "event", "session", "Driver", "Stint", "Compound"]
    )

    keys = ["season", "round", "event", "session", "Driver", "Stint", "Compound"]
    available_keys = [c for c in keys if c in detail.columns and c in chosen.columns]
    selected = detail.merge(
        chosen[available_keys + ["degradation_s_per_tyre_lap", "linear_fit_r2", "outlier_direction"]],
        on=available_keys, how="inner", suffixes=("", "_summary"), validate="many_to_one"
    )
    selected = selected.sort_values(available_keys + (["LapNumber"] if "LapNumber" in selected.columns else []))

    display_cols = [
        "event", "session", "Driver", "Compound", "Stint", "LapNumber",
        "lap_time_seconds", "tyrelife_numeric", "stint_lap_index",
        "lap_delta_from_previous_s", "TrackStatus", "Position",
        "PitOutTime", "PitInTime", "Deleted", "DeletedReason",
        "FreshTyre", "degradation_s_per_tyre_lap_summary",
        "linear_fit_r2_summary", "outlier_direction_summary",
    ]
    display_cols = [c for c in display_cols if c in selected.columns]

    print(f"\n========== TOP {args.top} POSITIVE AND NEGATIVE STINTS ==========")
    for _, row in chosen.sort_values("degradation_s_per_tyre_lap").iterrows():
        mask = pd.Series(True, index=selected.index)
        for key in keys:
            if key in selected.columns and key in row.index:
                if pd.isna(row[key]):
                    mask &= selected[key].isna()
                else:
                    mask &= selected[key].astype(str) == str(row[key])
        stint_rows = selected.loc[mask]
        print("\n" + "=" * 90)
        print(
            f"{row['event']} | {row['session']} | {row['Driver']} | "
            f"{row['Compound']} | Stint {row['Stint']} | "
            f"slope={row['degradation_s_per_tyre_lap']:.4f} s/tyre lap | "
            f"R2={row['linear_fit_r2']:.3f}"
        )
        print(stint_rows[display_cols].to_string(index=False))

if __name__ == "__main__":
    main()

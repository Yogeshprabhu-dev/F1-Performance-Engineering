import argparse
import importlib.util
from pathlib import Path

import pandas as pd

from src.utils.file_manager import ROOT


MANIFEST_PATH = ROOT / "data" / "manifests" / "season_collection_manifest.csv"
QUALITY_PATH = ROOT / "reports" / "quality" / "telemetry_quality_2024_v4_1.csv"


def resolve_project_path(value):
    """Resolve manifest paths relative to project root when they are not absolute."""
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def to_seconds(series):
    """Convert FastF1 timedelta-like values to seconds; numeric values stay numeric."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return pd.to_timedelta(series, errors="coerce").dt.total_seconds()


def bool_series(series, default=False):
    """Normalize booleans read from CSV without treating NaN as True."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(default)
    normalized = series.astype("string").str.strip().str.lower()
    mapping = {
        "true": True, "1": True, "yes": True,
        "false": False, "0": False, "no": False,
    }
    return normalized.map(mapping).fillna(default).astype(bool)


def read_quality(season):
    quality_path = ROOT / "reports" / "quality" / f"telemetry_quality_{season}_v4_1.csv"
    if not quality_path.exists():
        raise FileNotFoundError(
            f"Missing V4.1 quality report: {quality_path}\n"
            "Run the V4.1 quality analyzer before building the dataset."
        )
    quality = pd.read_csv(quality_path)

    required = {
        "round", "session", "driver", "quality_result",
        "car_quality_status", "position_quality_status",
        "distance_quality_status",
    }
    missing = required - set(quality.columns)
    if missing:
        raise ValueError(f"Quality report is missing columns: {sorted(missing)}")

    quality["round"] = pd.to_numeric(quality["round"], errors="coerce").astype("Int64")
    quality["session"] = quality["session"].astype(str)
    quality["driver"] = quality["driver"].astype(str)

    # Ensure the join key is unique before merging with every lap.
    duplicate_keys = quality.duplicated(["round", "session", "driver"], keep=False)
    if duplicate_keys.any():
        examples = quality.loc[
            duplicate_keys, ["round", "session", "driver"]
        ].head(10)
        raise ValueError(
            "Duplicate driver quality keys found. Resolve these before merging:\n"
            + examples.to_string(index=False)
        )

    return quality


def build_lap_dataset(season, manifest, quality):
    selected = manifest[
        (pd.to_numeric(manifest["season"], errors="coerce") == season)
        & (manifest["status"] == "SUCCESS")
    ].copy()

    frames = []
    missing_lap_files = []

    for _, row in selected.iterrows():
        lap_path = resolve_project_path(row["laps_file"])
        if not lap_path.exists():
            missing_lap_files.append(str(lap_path))
            continue

        laps = pd.read_csv(lap_path)
        if laps.empty:
            continue

        laps["season"] = int(row["season"])
        laps["round"] = int(row["round"])
        laps["event"] = row["event_name"]
        laps["session"] = str(row["session_code"])
        laps["session_name"] = row["session_name"]

        if "Driver" not in laps.columns:
            raise ValueError(f"'Driver' column missing in {lap_path}")

        laps["driver"] = laps["Driver"].astype(str)

        # Preserve the original lap-time column and add a numeric seconds field.
        laps["lap_time_seconds"] = to_seconds(laps["LapTime"])

        if "IsAccurate" in laps.columns:
            laps["is_accurate_flag"] = bool_series(laps["IsAccurate"])
        else:
            laps["is_accurate_flag"] = False

        if "Deleted" in laps.columns:
            # FastF1 may represent no deletion as NaN. Only explicit truth means deleted.
            deleted_values = laps["Deleted"]
            if pd.api.types.is_bool_dtype(deleted_values):
                laps["is_deleted_flag"] = deleted_values.fillna(False)
            else:
                normalized = deleted_values.astype("string").str.strip().str.lower()
                laps["is_deleted_flag"] = normalized.isin(["true", "1", "yes"])
        else:
            laps["is_deleted_flag"] = False

        pit_out_present = (
            laps["PitOutTime"].notna()
            if "PitOutTime" in laps.columns
            else pd.Series(False, index=laps.index)
        )
        pit_in_present = (
            laps["PitInTime"].notna()
            if "PitInTime" in laps.columns
            else pd.Series(False, index=laps.index)
        )
        laps["is_pit_entry_or_exit_lap"] = pit_out_present | pit_in_present

        laps["lap_time_available"] = laps["lap_time_seconds"].notna()
        laps["standard_lap_eligible"] = (
            laps["lap_time_available"]
            & laps["is_accurate_flag"]
            & ~laps["is_deleted_flag"]
            & ~laps["is_pit_entry_or_exit_lap"]
        )

        frames.append(laps)

    if missing_lap_files:
        preview = "\n".join(missing_lap_files[:20])
        raise FileNotFoundError(
            f"{len(missing_lap_files)} manifest lap files are missing. "
            f"First missing paths:\n{preview}"
        )

    if not frames:
        raise ValueError(f"No lap records found for season {season}.")

    all_laps = pd.concat(frames, ignore_index=True)

    quality_columns = [
        "round", "session", "driver",
        "quality_result",
        "car_quality_status",
        "position_quality_status",
        "distance_quality_status",
        "car_coverage_status",
        "position_coverage_status",
        "distance_coverage_status",
        "quality_issues",
        "quality_warnings",
    ]
    quality_subset = quality[
        [column for column in quality_columns if column in quality.columns]
    ].copy()

    all_laps["round"] = pd.to_numeric(
        all_laps["round"], errors="coerce"
    ).astype("Int64")
    all_laps["session"] = all_laps["session"].astype(str)
    all_laps["driver"] = all_laps["driver"].astype(str)

    all_laps = all_laps.merge(
        quality_subset,
        on=["round", "session", "driver"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    all_laps["quality_record_found"] = all_laps["_merge"].eq("both")
    all_laps.drop(columns=["_merge"], inplace=True)

    # Stream eligibility is independent. Partial streams are flagged, not silently
    # treated as fully eligible or removed.
    all_laps["car_stream_eligible"] = (
        all_laps["quality_record_found"]
        & all_laps["car_quality_status"].isin(["PASS", "PARTIAL"])
    )
    all_laps["position_stream_eligible"] = (
        all_laps["quality_record_found"]
        & all_laps["position_quality_status"].isin(["PASS", "PARTIAL"])
    )
    all_laps["distance_stream_eligible"] = (
        all_laps["quality_record_found"]
        & all_laps["distance_quality_status"].isin(["PASS", "PARTIAL"])
    )

    all_laps["fully_valid_telemetry"] = (
        all_laps["car_quality_status"].eq("PASS")
        & all_laps["position_quality_status"].eq("PASS")
        & all_laps["distance_quality_status"].eq("PASS")
    )

    all_laps["performance_analysis_eligible"] = (
        all_laps["standard_lap_eligible"]
        & all_laps["quality_record_found"]
    )

    return all_laps, selected


def build_driver_performance(all_laps):
    eligible = all_laps[all_laps["standard_lap_eligible"]].copy()

    group_columns = ["season", "round", "event", "session", "driver", "Team"]
    # Team can be missing in some source rows; keep those rows rather than dropping them.
    if "Team" not in eligible.columns:
        eligible["Team"] = pd.NA

    summary = (
        eligible.groupby(group_columns, dropna=False)
        .agg(
            eligible_laps=("lap_time_seconds", "size"),
            best_lap_seconds=("lap_time_seconds", "min"),
            median_lap_seconds=("lap_time_seconds", "median"),
            mean_lap_seconds=("lap_time_seconds", "mean"),
            mean_tyre_life=("TyreLife", "mean") if "TyreLife" in eligible.columns
            else ("lap_time_seconds", "size"),
        )
        .reset_index()
    )

    total_counts = (
        all_laps.groupby(
            ["season", "round", "event", "session", "driver"],
            dropna=False,
        )
        .agg(
            total_lap_records=("driver", "size"),
            timed_laps=("lap_time_available", "sum"),
            accurate_laps=("is_accurate_flag", "sum"),
            deleted_laps=("is_deleted_flag", "sum"),
            pit_entry_exit_laps=("is_pit_entry_or_exit_lap", "sum"),
        )
        .reset_index()
    )

    summary = summary.merge(
        total_counts,
        on=["season", "round", "event", "session", "driver"],
        how="left",
        validate="one_to_one",
    )
    return summary


def build_telemetry_index(season, selected, quality):
    records = []

    quality_lookup = quality.set_index(
        ["round", "session", "driver"], drop=False
    )

    for _, row in selected.iterrows():
        lap_path = resolve_project_path(row["laps_file"])
        session_dir = lap_path.parent.parent
        telemetry_dir = session_dir / "telemetry_all_drivers"
        metadata_path = telemetry_dir / "lap_metadata.csv"

        metadata = pd.read_csv(metadata_path) if metadata_path.exists() else pd.DataFrame()

        if metadata.empty or "driver" not in metadata.columns:
            continue

        for record in metadata.to_dict("records"):
            driver = str(record["driver"])
            key = (int(row["round"]), str(row["session_code"]), driver)

            quality_record = (
                quality_lookup.loc[key].to_dict()
                if key in quality_lookup.index
                else {}
            )

            def resolve_metadata_path(value):
                if pd.isna(value) or not str(value).strip():
                    return None
                candidate = Path(str(value))
                if candidate.is_absolute():
                    return str(candidate)
                return str(ROOT / candidate)

            records.append({
                "season": season,
                "round": int(row["round"]),
                "event": row["event_name"],
                "session": str(row["session_code"]),
                "driver": driver,
                "driver_number": record.get("driver_number"),
                "team": record.get("team"),
                "lap_number": record.get("lap_number"),
                "lap_time_seconds": record.get("lap_time_seconds"),
                "compound": record.get("compound"),
                "tyre_life": record.get("tyre_life"),
                "is_accurate": record.get("is_accurate"),
                "car_samples": record.get("car_samples"),
                "position_samples": record.get("position_samples"),
                "car_file": resolve_metadata_path(record.get("car_file")),
                "position_file": resolve_metadata_path(record.get("position_file")),
                "distance_file": resolve_metadata_path(record.get("distance_file")),
                "car_quality_status": quality_record.get("car_quality_status"),
                "position_quality_status": quality_record.get("position_quality_status"),
                "distance_quality_status": quality_record.get("distance_quality_status"),
                "quality_result": quality_record.get("quality_result"),
            })

    return pd.DataFrame(records)


def save_dataset(frame, base_path):
    """Always save CSV; save Parquet too when a supported engine is installed."""
    csv_path = base_path.with_suffix(".csv")
    frame.to_csv(csv_path, index=False)
    print(f"CSV: {csv_path}")

    if importlib.util.find_spec("pyarrow") or importlib.util.find_spec("fastparquet"):
        parquet_path = base_path.with_suffix(".parquet")
        frame.to_parquet(parquet_path, index=False)
        print(f"Parquet: {parquet_path}")
    else:
        print(
            f"Parquet skipped for {base_path.name}: "
            "install pyarrow to enable Parquet output (python -m pip install pyarrow)."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Build analysis-ready lap and telemetry index datasets."
    )
    parser.add_argument("--season", type=int, default=2024)
    args = parser.parse_args()

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest = pd.read_csv(MANIFEST_PATH)
    quality = read_quality(args.season)

    all_laps, selected = build_lap_dataset(args.season, manifest, quality)
    driver_performance = build_driver_performance(all_laps)
    telemetry_index = build_telemetry_index(args.season, selected, quality)

    output_dir = ROOT / "data" / "processed" / str(args.season)
    lap_dir = output_dir / "laps"
    performance_dir = output_dir / "driver_performance"
    telemetry_dir = output_dir / "telemetry"
    quality_dir = output_dir / "quality"

    for directory in (lap_dir, performance_dir, telemetry_dir, quality_dir):
        directory.mkdir(parents=True, exist_ok=True)

    save_dataset(all_laps, lap_dir / "all_laps")
    save_dataset(driver_performance, performance_dir / "driver_performance")
    save_dataset(telemetry_index, telemetry_dir / "telemetry_index")

    eligibility_columns = [
        "season", "round", "event", "session", "driver",
        "quality_result", "car_quality_status",
        "position_quality_status", "distance_quality_status",
        "car_stream_eligible", "position_stream_eligible",
        "distance_stream_eligible", "fully_valid_telemetry",
        "standard_lap_eligible", "performance_analysis_eligible",
        "quality_warnings",
    ]
    eligibility = all_laps[
        [column for column in eligibility_columns if column in all_laps.columns]
    ].drop_duplicates()

    save_dataset(eligibility, quality_dir / "analysis_eligibility")

    print("\n========== DATASET BUILD SUMMARY ==========")
    print("Season:", args.season)
    print("Successful sessions in manifest:", len(selected))
    print("Lap records:", len(all_laps))
    print("Driver performance rows:", len(driver_performance))
    print("Telemetry index rows:", len(telemetry_index))
    print("Quality join coverage:", f"{all_laps['quality_record_found'].mean():.2%}")
    print("Standard-lap eligible:", int(all_laps["standard_lap_eligible"].sum()))
    print("Performance-analysis eligible:", int(all_laps["performance_analysis_eligible"].sum()))
    print("Car stream eligible rows:", int(all_laps["car_stream_eligible"].sum()))
    print("Position stream eligible rows:", int(all_laps["position_stream_eligible"].sum()))
    print("Distance stream eligible rows:", int(all_laps["distance_stream_eligible"].sum()))
    print("Output directory:", output_dir)


if __name__ == "__main__":
    main()


import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils.file_manager import ROOT


MANIFEST = ROOT / "data" / "manifests" / "season_collection_manifest.csv"
OUTPUT_DIR = ROOT / "reports" / "quality"

REQUIRED_COLUMNS = {
    "car": [
        "Date", "RPM", "Speed", "nGear",
        "Throttle", "Brake", "DRS", "Time",
        "SessionTime"
    ],
    "distance": [
        "Date", "RPM", "Speed", "nGear",
        "Throttle", "Brake", "DRS", "Time",
        "SessionTime", "Distance"
    ],
    "position": [
        "Date", "Status", "X", "Y", "Z",
        "Time", "SessionTime"
    ],
}


def read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def analyze_file(path, file_type):
    result = {
        "file_exists": path.exists(),
        "samples": 0,
        "missing_values": None,
        "missing_required_columns": None,
        "median_interval_seconds": None,
        "max_interval_seconds": None,
        "time_monotonic": None,
        "distance_min_m": None,
        "distance_max_m": None,
        "distance_span_m": None,
        "distance_monotonic": None,
        "speed_nonzero_samples": None,
        "rpm_nonzero_samples": None,
        "throttle_nonzero_samples": None,
        "speed_unique_values": None,
        "rpm_unique_values": None,
        "throttle_unique_values": None,
        "position_unique_xy": None,
        "position_zero_xy_samples": None,
        "position_zero_xy_ratio": None,
        "error": None,
    }

    if not path.exists():
        result["error"] = "FILE_MISSING"
        return result

    df = read_csv(path)

    if df is None:
        result["error"] = "CSV_UNREADABLE"
        return result

    result["samples"] = len(df)

    if df.empty:
        result["error"] = "CSV_EMPTY"
        return result

    result["missing_values"] = int(df.isna().sum().sum())

    missing_columns = sorted(
        set(REQUIRED_COLUMNS[file_type]) - set(df.columns)
    )
    result["missing_required_columns"] = missing_columns

    if "Time" in df.columns:
        times = pd.to_timedelta(df["Time"], errors="coerce")

        if times.notna().all():
            result["time_monotonic"] = bool(
                times.is_monotonic_increasing
            )

            intervals = (
                times.diff()
                .dt.total_seconds()
                .dropna()
            )

            if not intervals.empty:
                result["median_interval_seconds"] = float(
                    intervals.median()
                )
                result["max_interval_seconds"] = float(
                    intervals.max()
                )
        else:
            result["error"] = "INVALID_TIME_VALUES"

    if file_type in ("car", "distance"):
        for column in ("Speed", "RPM", "Throttle"):
            if column not in df.columns:
                continue

            values = pd.to_numeric(df[column], errors="coerce").dropna()

            result[f"{column.lower()}_nonzero_samples"] = int(
                (values != 0).sum()
            )
            result[f"{column.lower()}_unique_values"] = int(
                values.nunique()
            )

    if file_type == "position" and {"X", "Y"}.issubset(df.columns):
        x = pd.to_numeric(df["X"], errors="coerce")
        y = pd.to_numeric(df["Y"], errors="coerce")

        valid = x.notna() & y.notna()
        valid_xy = pd.DataFrame({
            "X": x[valid],
            "Y": y[valid]
        })

        if not valid_xy.empty:
            zero_xy = (valid_xy["X"] == 0) & (valid_xy["Y"] == 0)

            result["position_unique_xy"] = int(
                len(valid_xy.drop_duplicates())
            )
            result["position_zero_xy_samples"] = int(zero_xy.sum())
            result["position_zero_xy_ratio"] = float(
                zero_xy.mean()
            )

    if file_type == "distance" and "Distance" in df.columns:
        distance = pd.to_numeric(
            df["Distance"], errors="coerce"
        ).dropna()

        if not distance.empty:
            result["distance_min_m"] = float(distance.min())
            result["distance_max_m"] = float(distance.max())
            result["distance_span_m"] = float(
                distance.max() - distance.min()
            )
            result["distance_monotonic"] = bool(
                distance.is_monotonic_increasing
            )

    return result


def analyze_session(row):
    laps_file = Path(row["laps_file"])
    session_dir = laps_file.parent.parent
    telemetry_dir = session_dir / "telemetry_all_drivers"

    metadata = read_csv(telemetry_dir / "lap_metadata.csv")
    statuses = read_csv(telemetry_dir / "driver_status.csv")

    metadata_by_driver = {}
    if (
        metadata is not None
        and not metadata.empty
        and "driver" in metadata.columns
    ):
        metadata_by_driver = {
            str(record["driver"]): record
            for record in metadata.to_dict("records")
        }

    status_by_driver = {}
    if (
        statuses is not None
        and not statuses.empty
        and {"driver", "status"}.issubset(statuses.columns)
    ):
        status_by_driver = {
            str(record["driver"]): record
            for record in statuses.to_dict("records")
        }

    drivers = set(metadata_by_driver) | set(status_by_driver)

    car_dir = telemetry_dir / "car"
    position_dir = telemetry_dir / "position"

    if car_dir.exists():
        for file in car_dir.glob("*_car_data.csv"):
            drivers.add(file.name.replace("_car_data.csv", ""))

    driver_results = []

    for driver in sorted(drivers):
        metadata_record = metadata_by_driver.get(driver, {})
        status_record = status_by_driver.get(driver, {})

        status = status_record.get("status")
        if not status:
            status = (
                "SUCCESS"
                if driver in metadata_by_driver
                else "UNKNOWN"
            )

        base = {
            "season": int(row["season"]),
            "round": int(row["round"]),
            "event": row["event_name"],
            "session": row["session_code"],
            "driver": driver,
            "status": status,
            "team": metadata_record.get("team"),
            "lap_number": metadata_record.get("lap_number"),
            "lap_time_seconds": metadata_record.get(
                "lap_time_seconds"
            ),
            "compound": metadata_record.get("compound"),
            "is_accurate": metadata_record.get("is_accurate"),
        }

        if status == "NO_VALID_LAP":
            base["quality_result"] = "NO_VALID_LAP"
            base["quality_issues"] = "NO_VALID_LAP"
            driver_results.append(base)
            continue

        files = {
            "car": car_dir / f"{driver}_car_data.csv",
            "distance": car_dir / f"{driver}_car_data_distance.csv",
            "position": position_dir / f"{driver}_position_data.csv",
        }

        analyses = {
            name: analyze_file(path, name)
            for name, path in files.items()
        }

        car = analyses["car"]
        distance = analyses["distance"]
        position = analyses["position"]

        base.update({
            "car_samples": car["samples"],
            "position_samples": position["samples"],
            "distance_samples": distance["samples"],

            "car_missing_values": car["missing_values"],
            "distance_missing_values": distance["missing_values"],
            "position_missing_values": position["missing_values"],

            "car_median_interval_s": car["median_interval_seconds"],
            "car_max_interval_s": car["max_interval_seconds"],
            "car_time_monotonic": car["time_monotonic"],

            "speed_nonzero_samples": car["speed_nonzero_samples"],
            "rpm_nonzero_samples": car["rpm_nonzero_samples"],
            "throttle_nonzero_samples": car["throttle_nonzero_samples"],

            "speed_unique_values": car["speed_unique_values"],
            "rpm_unique_values": car["rpm_unique_values"],
            "throttle_unique_values": car["throttle_unique_values"],

            "position_unique_xy": position["position_unique_xy"],
            "position_zero_xy_samples": position["position_zero_xy_samples"],
            "position_zero_xy_ratio": position["position_zero_xy_ratio"],

            "distance_min_m": distance["distance_min_m"],
            "distance_max_m": distance["distance_max_m"],
            "distance_span_m": distance["distance_span_m"],
            "distance_monotonic": distance["distance_monotonic"],

            "position_median_interval_s": position["median_interval_seconds"],
            "position_max_interval_s": position["max_interval_seconds"],
            "position_time_monotonic": position["time_monotonic"],
        })

        structural_issues = []

        for name, analysis in analyses.items():
            if analysis["error"]:
                structural_issues.append(
                    f"{name}:{analysis['error']}"
                )

            if analysis["missing_required_columns"]:
                structural_issues.append(
                    f"{name}:MISSING_COLUMNS:"
                    + ",".join(analysis["missing_required_columns"])
                )

            if analysis["missing_values"] not in (None, 0):
                structural_issues.append(
                    f"{name}:MISSING_VALUES"
                )

            if analysis["time_monotonic"] is False:
                structural_issues.append(
                    f"{name}:TIME_NOT_MONOTONIC"
                )

        if distance["distance_monotonic"] is False:
            structural_issues.append("DISTANCE_NOT_MONOTONIC")

        # Car signal validation.
        car_invalid = False

        signal_counts = [
            car["speed_nonzero_samples"],
            car["rpm_nonzero_samples"],
            car["throttle_nonzero_samples"],
        ]

        if all(value is not None for value in signal_counts):
            # All three signals are zero for every sample.
            if all(value == 0 for value in signal_counts):
                car_invalid = True

        # Position validation.
        position_invalid = False

        unique_xy = position["position_unique_xy"]
        zero_ratio = position["position_zero_xy_ratio"]

        if unique_xy is not None and zero_ratio is not None:
            if unique_xy <= 2 or zero_ratio >= 0.80:
                position_invalid = True

        if structural_issues:
            quality_result = "CHECK"
        elif car_invalid and position_invalid:
            quality_result = "CAR_AND_POSITION_INVALID"
        elif car_invalid:
            quality_result = "CAR_DATA_INVALID"
        elif position_invalid:
            quality_result = "POSITION_DATA_INVALID"
        else:
            quality_result = "PASS"

        quality_issues = []

        if car_invalid:
            quality_issues.append("CAR_SIGNALS_ALL_ZERO")

        if position_invalid:
            quality_issues.append(
                "POSITION_STATIONARY_OR_MOSTLY_ZERO"
            )

        quality_issues.extend(structural_issues)

        base["quality_result"] = quality_result
        base["quality_issues"] = "; ".join(quality_issues)

        driver_results.append(base)

    return driver_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2024)
    args = parser.parse_args()

    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    manifest = pd.read_csv(MANIFEST)

    selected = manifest[
        (manifest["season"] == args.season)
        & (manifest["status"] == "SUCCESS")
    ]

    print(f"\nSEASON {args.season} TELEMETRY QUALITY ANALYSIS V2")
    print(f"Sessions selected: {len(selected)}")
    print("=" * 70)

    all_results = []

    for _, row in selected.iterrows():
        results = analyze_session(row)
        all_results.extend(results)

        counts = pd.Series(
            [item["quality_result"] for item in results]
        ).value_counts().to_dict()

        print(
            f"{row['event_name']} | {row['session_code']} | "
            f"Drivers: {len(results)} | "
            f"Pass: {counts.get('PASS', 0)} | "
            f"Invalid: {sum(v for k, v in counts.items() if 'INVALID' in k)} | "
            f"Check: {counts.get('CHECK', 0)}"
        )

    report = pd.DataFrame(all_results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / f"telemetry_quality_{args.season}_v2.csv"
    json_path = OUTPUT_DIR / f"telemetry_quality_{args.season}_v2.json"

    report.to_csv(csv_path, index=False)

    summary = {
        "season": args.season,
        "sessions_analyzed": int(len(selected)),
        "driver_records": int(len(report)),
        "status_counts": (
            report["status"].value_counts().to_dict()
            if not report.empty else {}
        ),
        "quality_counts": (
            report["quality_result"].value_counts().to_dict()
            if not report.empty else {}
        ),
        "average_car_samples": (
            float(report["car_samples"].dropna().mean())
            if "car_samples" in report
            and report["car_samples"].notna().any()
            else None
        ),
        "average_position_samples": (
            float(report["position_samples"].dropna().mean())
            if "position_samples" in report
            and report["position_samples"].notna().any()
            else None
        ),
        "average_car_sampling_interval_seconds": (
            float(report["car_median_interval_s"].dropna().median())
            if "car_median_interval_s" in report
            and report["car_median_interval_s"].notna().any()
            else None
        ),
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, default=str)

    print("\n" + "=" * 70)
    print("SEASON QUALITY SUMMARY V2")
    print("=" * 70)
    print(json.dumps(summary, indent=4, default=str))

    print(f"\nCSV report:  {csv_path}")
    print(f"JSON report: {json_path}")


if __name__ == "__main__":
    main()

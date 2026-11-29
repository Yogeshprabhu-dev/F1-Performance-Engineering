import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils.file_manager import ROOT


MANIFEST = ROOT / "data" / "manifests" / "season_collection_manifest.csv"
OUTPUT_DIR = ROOT / "reports" / "quality"

REQUIRED = {
    "car": [
        "Date", "RPM", "Speed", "nGear", "Throttle",
        "Brake", "DRS", "Time", "SessionTime",
    ],
    "distance": [
        "Date", "RPM", "Speed", "nGear", "Throttle",
        "Brake", "DRS", "Time", "SessionTime", "Distance",
    ],
    "position": [
        "Date", "Status", "X", "Y", "Z", "Time", "SessionTime",
    ],
}


def read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def analyze_file(path, kind):
    """Collect structural, timing, sensor, and stream-specific diagnostics."""
    out = {
        "samples": 0,
        "missing_values": None,
        "missing_columns": None,
        "start_s": None,
        "end_s": None,
        "median_interval_s": None,
        "max_interval_s": None,
        "time_monotonic": None,
        "distance_span_m": None,
        "distance_monotonic": None,
        "speed_nonzero": None,
        "rpm_nonzero": None,
        "throttle_nonzero": None,
        "unique_xy": None,
        "zero_xy_ratio": None,
        "error": None,
    }

    if not path.exists():
        out["error"] = "FILE_MISSING"
        return out

    df = read_csv(path)

    if df is None:
        out["error"] = "CSV_UNREADABLE"
        return out

    out["samples"] = len(df)

    if df.empty:
        out["error"] = "CSV_EMPTY"
        return out

    out["missing_values"] = int(df.isna().sum().sum())
    out["missing_columns"] = sorted(set(REQUIRED[kind]) - set(df.columns))

    if "Time" in df.columns:
        timedeltas = pd.to_timedelta(df["Time"], errors="coerce")
        seconds = timedeltas.dt.total_seconds()
        valid = seconds.dropna()

        if len(valid):
            out["start_s"] = float(valid.iloc[0])
            out["end_s"] = float(valid.iloc[-1])
            out["time_monotonic"] = bool(
                timedeltas.notna().all() and timedeltas.is_monotonic_increasing
            )

            gaps = seconds.diff().dropna()
            if len(gaps):
                out["median_interval_s"] = float(gaps.median())
                out["max_interval_s"] = float(gaps.max())
        else:
            out["time_monotonic"] = False

    if kind in ("car", "distance"):
        for column, key in [
            ("Speed", "speed_nonzero"),
            ("RPM", "rpm_nonzero"),
            ("Throttle", "throttle_nonzero"),
        ]:
            if column in df.columns:
                values = pd.to_numeric(df[column], errors="coerce").dropna()
                out[key] = int((values != 0).sum())

    if kind == "distance" and "Distance" in df.columns:
        distance = pd.to_numeric(df["Distance"], errors="coerce").dropna()
        if len(distance):
            out["distance_span_m"] = float(distance.max() - distance.min())
            out["distance_monotonic"] = bool(distance.is_monotonic_increasing)

    if kind == "position" and {"X", "Y"}.issubset(df.columns):
        x = pd.to_numeric(df["X"], errors="coerce")
        y = pd.to_numeric(df["Y"], errors="coerce")
        valid = x.notna() & y.notna()

        if valid.any():
            xy = pd.DataFrame({"X": x[valid], "Y": y[valid]})
            out["unique_xy"] = int(len(xy.drop_duplicates()))
            out["zero_xy_ratio"] = float(
                ((xy["X"] == 0) & (xy["Y"] == 0)).mean()
            )

    return out


def structural_problems(item):
    """Return structural problems for one stream, without involving other streams."""
    problems = []

    if item["error"]:
        problems.append(item["error"])

    if item["missing_columns"]:
        problems.append("MISSING_COLUMNS")

    if item["missing_values"] not in (None, 0):
        problems.append("MISSING_VALUES")

    if item["time_monotonic"] is False:
        problems.append("TIME_NOT_MONOTONIC")

    return problems


def analyze_driver(
    row,
    telemetry_dir,
    driver,
    meta,
    status,
    coverage_tol,
    gap_tol,
    zero_ratio,
):
    driver_status = status.get("status") or ("SUCCESS" if meta else "UNKNOWN")

    base = {
        "season": int(row["season"]),
        "round": int(row["round"]),
        "event": row["event_name"],
        "session": row["session_code"],
        "driver": driver,
        "status": driver_status,
        "team": meta.get("team"),
        "lap_number": meta.get("lap_number"),
        "lap_time_seconds": meta.get("lap_time_seconds"),
        "compound": meta.get("compound"),
        "is_accurate": meta.get("is_accurate"),
    }

    if driver_status == "NO_VALID_LAP":
        base.update({
            "car_quality_status": "NOT_ASSESSED",
            "position_quality_status": "NOT_ASSESSED",
            "distance_quality_status": "NOT_ASSESSED",
            "quality_result": "NO_VALID_LAP",
            "quality_issues": "",
            "quality_warnings": "",
        })
        return base

    files = {
        "car": telemetry_dir / "car" / f"{driver}_car_data.csv",
        "distance": telemetry_dir / "car" / f"{driver}_car_data_distance.csv",
        "position": telemetry_dir / "position" / f"{driver}_position_data.csv",
    }
    analyses = {kind: analyze_file(path, kind) for kind, path in files.items()}

    car = analyses["car"]
    distance = analyses["distance"]
    position = analyses["position"]

    try:
        lap_time = float(meta.get("lap_time_seconds"))
        if pd.isna(lap_time) or lap_time <= 0:
            lap_time = None
    except (TypeError, ValueError):
        lap_time = None

    def coverage(item):
        if (
            lap_time is None
            or item["start_s"] is None
            or item["end_s"] is None
        ):
            return "UNKNOWN"

        if (
            item["start_s"] > coverage_tol
            or lap_time - item["end_s"] > coverage_tol
        ):
            return "PARTIAL"

        return "COMPLETE"

    car_coverage = coverage(car)
    position_coverage = coverage(position)
    distance_coverage = coverage(distance)

    base.update({
        "car_samples": car["samples"],
        "distance_samples": distance["samples"],
        "position_samples": position["samples"],
        "car_missing_values": car["missing_values"],
        "distance_missing_values": distance["missing_values"],
        "position_missing_values": position["missing_values"],
        "car_start_offset_s": car["start_s"],
        "car_end_offset_s": car["end_s"],
        "position_start_offset_s": position["start_s"],
        "position_end_offset_s": position["end_s"],
        "car_coverage_status": car_coverage,
        "position_coverage_status": position_coverage,
        "distance_coverage_status": distance_coverage,
        "car_median_interval_s": car["median_interval_s"],
        "car_max_interval_s": car["max_interval_s"],
        "position_median_interval_s": position["median_interval_s"],
        "position_max_interval_s": position["max_interval_s"],
        "car_time_monotonic": car["time_monotonic"],
        "position_time_monotonic": position["time_monotonic"],
        "distance_span_m": distance["distance_span_m"],
        "distance_monotonic": distance["distance_monotonic"],
        "speed_nonzero_samples": car["speed_nonzero"],
        "rpm_nonzero_samples": car["rpm_nonzero"],
        "throttle_nonzero_samples": car["throttle_nonzero"],
        "position_unique_xy": position["unique_xy"],
        "position_zero_xy_ratio": position["zero_xy_ratio"],
    })

    car_problems = structural_problems(car)
    position_problems = structural_problems(position)
    distance_problems = structural_problems(distance)

    sensor_counts = [
        car["speed_nonzero"],
        car["rpm_nonzero"],
        car["throttle_nonzero"],
    ]
    car_all_zero = (
        car["samples"] > 0
        and all(value == 0 for value in sensor_counts)
    )

    position_invalid = (
        position["samples"] == 0
        or (
            position["unique_xy"] is not None
            and position["unique_xy"] <= 2
        )
        or (
            position["zero_xy_ratio"] is not None
            and position["zero_xy_ratio"] >= zero_ratio
        )
    )

    if car_all_zero:
        car_problems.append("SIGNALS_ALL_ZERO")

    if position_invalid:
        position_problems.append("STATIONARY_OR_MOSTLY_ZERO")

    car_invalid = bool(car_problems)
    position_is_invalid = bool(position_problems)

    # Assign each stream its own status. Distance never changes car/position status.
    if car_invalid:
        car_stream_status = "INVALID"
    elif car_coverage == "PARTIAL":
        car_stream_status = "PARTIAL"
    elif car_coverage == "UNKNOWN":
        car_stream_status = "CHECK"
    else:
        car_stream_status = "PASS"

    if position_is_invalid:
        position_stream_status = "INVALID"
    elif position_coverage == "PARTIAL":
        position_stream_status = "PARTIAL"
    elif position_coverage == "UNKNOWN":
        position_stream_status = "CHECK"
    else:
        position_stream_status = "PASS"

    distance_stationary = (
        distance["distance_span_m"] is not None
        and distance["distance_span_m"] <= 1.0
    )

    distance_signals_all_zero = (
        distance["samples"] > 0
        and all(
            distance[key] == 0
            for key in (
                "speed_nonzero",
                "rpm_nonzero",
                "throttle_nonzero",
            )
        )
    )

    if distance["error"]:
        distance_stream_status = "MISSING_OR_UNREADABLE"
    elif distance_problems:
        distance_stream_status = "CHECK"
    elif distance["distance_monotonic"] is False:
        distance_stream_status = "INVALID"
    elif distance_stationary or distance_signals_all_zero:
        distance_stream_status = "INVALID"
    elif distance["distance_span_m"] is None:
        distance_stream_status = "CHECK"
    elif distance_coverage == "PARTIAL":
        distance_stream_status = "PARTIAL"
    elif distance_coverage == "UNKNOWN":
        distance_stream_status = "CHECK"
    else:
        distance_stream_status = "PASS"

    base["car_quality_status"] = car_stream_status
    base["position_quality_status"] = position_stream_status
    base["distance_quality_status"] = distance_stream_status

    issues = []
    warnings = []

    for problem in car_problems:
        issues.append(f"CAR_{problem}")

    for problem in position_problems:
        issues.append(f"POSITION_{problem}")

    # Distance is deliberately diagnostic-only: it cannot invalidate car or position.
    if distance_stream_status == "MISSING_OR_UNREADABLE":
        warnings.append("DISTANCE_FILE_MISSING_OR_UNREADABLE")
    elif distance_stream_status == "CHECK":
        warnings.append("DISTANCE_DATA_CHECK_REQUIRED")
    elif distance_stream_status == "INVALID":
        if distance_stationary or distance_signals_all_zero:
            warnings.append("DISTANCE_STATIONARY_OR_ALL_ZERO")
        else:
            warnings.append("DISTANCE_NOT_MONOTONIC")
    elif distance_stream_status == "PARTIAL":
        warnings.append("DISTANCE_DATA_PARTIAL_COVERAGE")

    if (
        car["max_interval_s"] is not None
        and car["max_interval_s"] > gap_tol
    ):
        warnings.append("CAR_SAMPLING_GAP")

    if (
        position["max_interval_s"] is not None
        and position["max_interval_s"] > gap_tol
    ):
        warnings.append("POSITION_SAMPLING_GAP")

    if car_coverage == "PARTIAL":
        warnings.append("CAR_DATA_PARTIAL_COVERAGE")

    if position_coverage == "PARTIAL":
        warnings.append("POSITION_DATA_PARTIAL_COVERAGE")

    # Overall result reflects car and position only.
    if car_invalid and position_is_invalid:
        result = "CAR_AND_POSITION_INVALID"
    elif car_invalid:
        result = "CAR_DATA_INVALID"
    elif position_is_invalid:
        result = "POSITION_DATA_INVALID"
    elif car_coverage == "PARTIAL" and position_coverage == "PARTIAL":
        result = "CAR_AND_POSITION_PARTIAL"
    elif car_coverage == "PARTIAL":
        result = "CAR_DATA_PARTIAL"
    elif position_coverage == "PARTIAL":
        result = "POSITION_DATA_PARTIAL"
    elif car_coverage == "UNKNOWN" or position_coverage == "UNKNOWN":
        result = "CHECK"
    else:
        result = "PASS"

    base["quality_result"] = result
    base["quality_issues"] = ";".join(dict.fromkeys(issues))
    base["quality_warnings"] = ";".join(dict.fromkeys(warnings))

    return base


def analyze_session(row, coverage_tol, gap_tol, zero_ratio):
    session_dir = Path(row["laps_file"]).parent.parent
    telemetry_dir = session_dir / "telemetry_all_drivers"

    metadata = read_csv(telemetry_dir / "lap_metadata.csv")
    statuses = read_csv(telemetry_dir / "driver_status.csv")

    meta_by = {}
    if (
        metadata is not None
        and not metadata.empty
        and "driver" in metadata.columns
    ):
        meta_by = {
            str(record["driver"]): record
            for record in metadata.to_dict("records")
        }

    status_by = {}
    if (
        statuses is not None
        and not statuses.empty
        and {"driver", "status"}.issubset(statuses.columns)
    ):
        status_by = {
            str(record["driver"]): record
            for record in statuses.to_dict("records")
        }

    drivers = set(meta_by) | set(status_by)
    car_dir = telemetry_dir / "car"

    if car_dir.exists():
        drivers.update(
            path.name.replace("_car_data.csv", "")
            for path in car_dir.glob("*_car_data.csv")
        )

    return [
        analyze_driver(
            row,
            telemetry_dir,
            driver,
            meta_by.get(driver, {}),
            status_by.get(driver, {}),
            coverage_tol,
            gap_tol,
            zero_ratio,
        )
        for driver in sorted(drivers)
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Read-only V4.1 telemetry quality analysis."
    )
    parser.add_argument("--season", type=int, default=2024)
    parser.add_argument("--coverage-tolerance", type=float, default=1.0)
    parser.add_argument("--gap-warning", type=float, default=2.0)
    parser.add_argument(
        "--position-zero-ratio-warning",
        type=float,
        default=0.80,
    )
    args = parser.parse_args()

    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    manifest = pd.read_csv(MANIFEST)
    selected = manifest[
        (manifest["season"] == args.season)
        & (manifest["status"] == "SUCCESS")
    ]

    print(f"\nSEASON {args.season} TELEMETRY QUALITY ANALYSIS V4.1")
    print(f"Sessions selected: {len(selected)}")
    print("=" * 70)

    results = []
    for _, row in selected.iterrows():
        session_results = analyze_session(
            row,
            args.coverage_tolerance,
            args.gap_warning,
            args.position_zero_ratio_warning,
        )
        results.extend(session_results)

        counts = pd.Series(
            [record["quality_result"] for record in session_results]
        ).value_counts().to_dict()

        print(
            f"{row['event_name']} | {row['session_code']} | "
            f"Drivers: {len(session_results)} | "
            f"PASS: {counts.get('PASS', 0)} | "
            f"Partial: {sum(value for key, value in counts.items() if 'PARTIAL' in key)} | "
            f"Invalid: {sum(value for key, value in counts.items() if 'INVALID' in key)} | "
            f"No valid lap: {counts.get('NO_VALID_LAP', 0)} | "
            f"CHECK: {counts.get('CHECK', 0)}"
        )

    report = pd.DataFrame(results)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / f"telemetry_quality_{args.season}_v4_1.csv"
    json_path = OUTPUT_DIR / f"telemetry_quality_{args.season}_v4_1.json"

    report.to_csv(csv_path, index=False)

    quality_counts = (
        report["quality_result"].value_counts().to_dict()
        if not report.empty
        else {}
    )

    warning_counts = {}
    for value in report.get(
        "quality_warnings",
        pd.Series(dtype=str),
    ).fillna(""):
        for warning in filter(None, value.split(";")):
            warning_counts[warning] = warning_counts.get(warning, 0) + 1

    stream_counts = {}
    for column in (
        "car_quality_status",
        "position_quality_status",
        "distance_quality_status",
    ):
        stream_counts[column] = (
            report[column].value_counts().to_dict()
            if not report.empty and column in report
            else {}
        )

    summary = {
        "version": "4.1",
        "season": args.season,
        "sessions_analyzed": int(len(selected)),
        "driver_records": int(len(report)),
        "quality_counts": quality_counts,
        "stream_quality_counts": stream_counts,
        "warning_counts": warning_counts,
        "thresholds": {
            "coverage_tolerance_seconds": args.coverage_tolerance,
            "sampling_gap_warning_seconds": args.gap_warning,
            "position_zero_xy_ratio_warning": args.position_zero_ratio_warning,
            "distance_stationary_span_threshold_m": 1.0,
        },
        "classification_note": (
            "Overall quality_result is based on car and position streams. "
            "Distance quality is reported separately and cannot invalidate "
            "otherwise usable car or position telemetry."
        ),
    }

    json_path.write_text(
        json.dumps(summary, indent=4, default=str),
        encoding="utf-8",
    )

    print("\nV4 SUMMARY")
    print(json.dumps(summary, indent=4))
    print(f"\nCSV report: {csv_path}")
    print(f"JSON report: {json_path}")


if __name__ == "__main__":
    main()

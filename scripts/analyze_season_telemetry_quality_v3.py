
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
        "Brake", "DRS", "Time", "SessionTime"
    ],
    "distance": [
        "Date", "RPM", "Speed", "nGear", "Throttle",
        "Brake", "DRS", "Time", "SessionTime", "Distance"
    ],
    "position": [
        "Date", "Status", "X", "Y", "Z", "Time", "SessionTime"
    ],
}


def read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def analyze_file(path, kind):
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

    out["missing_columns"] = sorted(
        set(REQUIRED[kind]) - set(df.columns)
    )

    if "Time" in df:
        t = pd.to_timedelta(df["Time"], errors="coerce")
        sec = t.dt.total_seconds()
        valid = sec.dropna()

        if len(valid):
            out["start_s"] = float(valid.iloc[0])
            out["end_s"] = float(valid.iloc[-1])

            out["time_monotonic"] = bool(
                t.notna().all() and t.is_monotonic_increasing
            )

            gaps = sec.diff().dropna()

            if len(gaps):
                out["median_interval_s"] = float(gaps.median())
                out["max_interval_s"] = float(gaps.max())

    if kind in ("car", "distance"):
        for col, key in [
            ("Speed", "speed_nonzero"),
            ("RPM", "rpm_nonzero"),
            ("Throttle", "throttle_nonzero"),
        ]:
            if col in df:
                vals = pd.to_numeric(
                    df[col], errors="coerce"
                ).dropna()

                out[key] = int((vals != 0).sum())

    if kind == "distance" and "Distance" in df:
        d = pd.to_numeric(
            df["Distance"], errors="coerce"
        ).dropna()

        if len(d):
            out["distance_span_m"] = float(d.max() - d.min())
            out["distance_monotonic"] = bool(
                d.is_monotonic_increasing
            )

    if kind == "position" and {"X", "Y"}.issubset(df.columns):
        x = pd.to_numeric(df["X"], errors="coerce")
        y = pd.to_numeric(df["Y"], errors="coerce")

        valid = x.notna() & y.notna()

        if valid.any():
            xy = pd.DataFrame({
                "X": x[valid],
                "Y": y[valid]
            })

            out["unique_xy"] = int(
                len(xy.drop_duplicates())
            )

            out["zero_xy_ratio"] = float(
                ((xy.X == 0) & (xy.Y == 0)).mean()
            )

    return out


def analyze_driver(
    row,
    telemetry_dir,
    driver,
    meta,
    status,
    coverage_tol,
    gap_tol,
    zero_ratio
):
    driver_status = status.get("status") or (
        "SUCCESS" if meta else "UNKNOWN"
    )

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
            "quality_result": "NO_VALID_LAP",
            "quality_issues": "",
            "quality_warnings": ""
        })
        return base

    files = {
        "car": telemetry_dir / "car" / f"{driver}_car_data.csv",
        "distance": telemetry_dir / "car" / f"{driver}_car_data_distance.csv",
        "position": telemetry_dir / "position" / f"{driver}_position_data.csv",
    }

    analyses = {
        k: analyze_file(v, k)
        for k, v in files.items()
    }

    car = analyses["car"]
    dist = analyses["distance"]
    pos = analyses["position"]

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

    car_cov = coverage(car)
    pos_cov = coverage(pos)

    base.update({
        "car_samples": car["samples"],
        "distance_samples": dist["samples"],
        "position_samples": pos["samples"],

        "car_missing_values": car["missing_values"],
        "distance_missing_values": dist["missing_values"],
        "position_missing_values": pos["missing_values"],

        "car_start_offset_s": car["start_s"],
        "car_end_offset_s": car["end_s"],

        "position_start_offset_s": pos["start_s"],
        "position_end_offset_s": pos["end_s"],

        "car_coverage_status": car_cov,
        "position_coverage_status": pos_cov,

        "car_median_interval_s": car["median_interval_s"],
        "car_max_interval_s": car["max_interval_s"],

        "position_median_interval_s": pos["median_interval_s"],
        "position_max_interval_s": pos["max_interval_s"],

        "car_time_monotonic": car["time_monotonic"],
        "position_time_monotonic": pos["time_monotonic"],

        "distance_span_m": dist["distance_span_m"],
        "distance_monotonic": dist["distance_monotonic"],

        "speed_nonzero_samples": car["speed_nonzero"],
        "rpm_nonzero_samples": car["rpm_nonzero"],
        "throttle_nonzero_samples": car["throttle_nonzero"],

        "position_unique_xy": pos["unique_xy"],
        "position_zero_xy_ratio": pos["zero_xy_ratio"],
    })

    issues = []
    warnings = []

    # Structural validation
    for name, item in analyses.items():

        if item["error"]:
            issues.append(
                f"{name.upper()}_{item['error']}"
            )

        if item["missing_columns"]:
            issues.append(
                f"{name.upper()}_MISSING_COLUMNS"
            )

        if item["missing_values"] not in (None, 0):
            issues.append(
                f"{name.upper()}_MISSING_VALUES"
            )

        if item["time_monotonic"] is False:
            issues.append(
                f"{name.upper()}_TIME_NOT_MONOTONIC"
            )

    if dist["distance_monotonic"] is False:
        issues.append("DISTANCE_NOT_MONOTONIC")

    # Car sensor validation
    sensor_counts = [
        car["speed_nonzero"],
        car["rpm_nonzero"],
        car["throttle_nonzero"]
    ]

    car_all_zero = (
        car["samples"] > 0
        and all(v == 0 for v in sensor_counts)
    )

    # Position validation
    pos_invalid = (
        pos["samples"] == 0
        or (
            pos["unique_xy"] is not None
            and pos["unique_xy"] <= 2
        )
        or (
            pos["zero_xy_ratio"] is not None
            and pos["zero_xy_ratio"] >= zero_ratio
        )
    )

    # Sampling gap warnings
    if (
        car["max_interval_s"] is not None
        and car["max_interval_s"] > gap_tol
    ):
        warnings.append("CAR_SAMPLING_GAP")

    if (
        pos["max_interval_s"] is not None
        and pos["max_interval_s"] > gap_tol
    ):
        warnings.append("POSITION_SAMPLING_GAP")

    # Coverage warnings
    if car_cov == "PARTIAL":
        warnings.append("CAR_DATA_PARTIAL_COVERAGE")

    if pos_cov == "PARTIAL":
        warnings.append("POSITION_DATA_PARTIAL_COVERAGE")

    # Sensor issues
    if car_all_zero:
        issues.append("CAR_SIGNALS_ALL_ZERO")

    if pos_invalid:
        issues.append("POSITION_STATIONARY_OR_MOSTLY_ZERO")

    # Final classification
    if car_all_zero and pos_invalid:
        result = "CAR_AND_POSITION_INVALID"

    elif car_all_zero:
        result = "CAR_DATA_INVALID"

    elif pos_invalid:
        result = "POSITION_DATA_INVALID"

    elif issues:
        result = "CHECK"

    elif car_cov == "PARTIAL":
        result = "CAR_DATA_PARTIAL"

    elif pos_cov == "PARTIAL":
        result = "POSITION_DATA_PARTIAL"

    else:
        result = "PASS"

    base["quality_result"] = result

    base["quality_issues"] = ";".join(
        dict.fromkeys(issues)
    )

    base["quality_warnings"] = ";".join(
        dict.fromkeys(warnings)
    )

    return base


def analyze_session(
    row,
    coverage_tol,
    gap_tol,
    zero_ratio
):
    session_dir = Path(row["laps_file"]).parent.parent

    telemetry_dir = (
        session_dir / "telemetry_all_drivers"
    )

    metadata = read_csv(
        telemetry_dir / "lap_metadata.csv"
    )

    statuses = read_csv(
        telemetry_dir / "driver_status.csv"
    )

    meta_by = {}

    if (
        metadata is not None
        and not metadata.empty
        and "driver" in metadata
    ):
        meta_by = {
            str(r["driver"]): r
            for r in metadata.to_dict("records")
        }

    status_by = {}

    if (
        statuses is not None
        and not statuses.empty
        and {"driver", "status"}.issubset(statuses.columns)
    ):
        status_by = {
            str(r["driver"]): r
            for r in statuses.to_dict("records")
        }

    drivers = set(meta_by) | set(status_by)

    car_dir = telemetry_dir / "car"

    if car_dir.exists():
        drivers.update(
            p.name.replace("_car_data.csv", "")
            for p in car_dir.glob("*_car_data.csv")
        )

    return [
        analyze_driver(
            row,
            telemetry_dir,
            d,
            meta_by.get(d, {}),
            status_by.get(d, {}),
            coverage_tol,
            gap_tol,
            zero_ratio,
        )
        for d in sorted(drivers)
    ]


def main():

    parser = argparse.ArgumentParser(
        description="Read-only V3 telemetry quality analysis."
    )

    parser.add_argument(
        "--season",
        type=int,
        default=2024
    )

    parser.add_argument(
        "--coverage-tolerance",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--gap-warning",
        type=float,
        default=2.0
    )

    parser.add_argument(
        "--position-zero-ratio-warning",
        type=float,
        default=0.80
    )

    args = parser.parse_args()

    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    manifest = pd.read_csv(MANIFEST)

    selected = manifest[
        (manifest["season"] == args.season)
        & (manifest["status"] == "SUCCESS")
    ]

    print(
        f"\nSEASON {args.season} TELEMETRY QUALITY ANALYSIS V3"
    )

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
            [r["quality_result"] for r in session_results]
        ).value_counts().to_dict()

        print(
            f"{row['event_name']} | {row['session_code']} | "
            f"Drivers: {len(session_results)} | "
            f"PASS: {counts.get('PASS', 0)} | "
            f"Partial: "
            f"{counts.get('CAR_DATA_PARTIAL', 0) + counts.get('POSITION_DATA_PARTIAL', 0)} | "
            f"Invalid: "
            f"{sum(v for k, v in counts.items() if 'INVALID' in k)} | "
            f"No valid lap: {counts.get('NO_VALID_LAP', 0)} | "
            f"CHECK: {counts.get('CHECK', 0)}"
        )

    report = pd.DataFrame(results)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        OUTPUT_DIR /
        f"telemetry_quality_{args.season}_v3.csv"
    )

    json_path = (
        OUTPUT_DIR /
        f"telemetry_quality_{args.season}_v3.json"
    )

    report.to_csv(
        csv_path,
        index=False
    )

    quality_counts = (
        report["quality_result"].value_counts().to_dict()
        if not report.empty else {}
    )

    warning_counts = {}

    for value in report.get(
        "quality_warnings",
        pd.Series(dtype=str)
    ).fillna(""):

        for warning in filter(None, value.split(";")):

            warning_counts[warning] = (
                warning_counts.get(warning, 0) + 1
            )

    summary = {
        "version": 3,
        "season": args.season,
        "sessions_analyzed": int(len(selected)),
        "driver_records": int(len(report)),
        "quality_counts": quality_counts,
        "warning_counts": warning_counts,
        "thresholds": {
            "coverage_tolerance_seconds": args.coverage_tolerance,
            "sampling_gap_warning_seconds": args.gap_warning,
            "position_zero_xy_ratio_warning": args.position_zero_ratio_warning,
        },
    }

    json_path.write_text(
        json.dumps(summary, indent=4, default=str),
        encoding="utf-8"
    )

    print("\nV3 SUMMARY")
    print(json.dumps(summary, indent=4))

    print(f"\nCSV report: {csv_path}")
    print(f"JSON report: {json_path}")


if __name__ == "__main__":
    main()

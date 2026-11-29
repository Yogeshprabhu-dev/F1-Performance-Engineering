
from pathlib import Path
import argparse
import pandas as pd


ROOT = Path.cwd()

INPUT_FILE = ROOT / "reports" / "quality" / "telemetry_quality_2024_v3.csv"
OUTPUT_DIR = ROOT / "reports" / "quality"

SESSION_DIRS = {
    "FP1": "practice_1",
    "FP2": "practice_2",
    "FP3": "practice_3",
    "Q": "qualifying",
    "R": "race",
    "S": "sprint",
    "SQ": "sprint_qualifying",
}


def safe_float(value):
    try:
        result = float(value)
        if pd.isna(result):
            return None
        return result
    except (TypeError, ValueError):
        return None


def calculate_coverage(start, end, lap_time):
    start = safe_float(start)
    end = safe_float(end)
    lap_time = safe_float(lap_time)

    if start is None or end is None or lap_time is None:
        return None

    if lap_time <= 0 or end < start:
        return None

    duration = end - start
    return round(min(duration / lap_time, 1.0) * 100, 2)


def find_session_directory(row):
    season = int(row["season"])
    round_number = int(row["round"])
    session = str(row["session"]).strip().upper()

    session_dir_name = SESSION_DIRS.get(session)
    if not session_dir_name:
        return None

    season_dir = ROOT / "data" / "raw" / str(season)

    if not season_dir.exists():
        return None

    event_dirs = list(
        season_dir.glob(f"{round_number:02d}_*")
    )

    if not event_dirs:
        return None

    event_dir = event_dirs[0]
    session_dir = event_dir / session_dir_name

    if session_dir.exists():
        return session_dir

    return None


def inspect_distance_file(row):
    session_dir = find_session_directory(row)

    result = {
        "distance_file_found": False,
        "distance_samples_actual": None,
        "distance_start_m": None,
        "distance_end_m": None,
        "distance_span_actual_m": None,
        "distance_monotonic_actual": None,
        "distance_all_zero": None,
        "distance_error": None,
    }

    if session_dir is None:
        result["distance_error"] = "SESSION_DIRECTORY_NOT_FOUND"
        return result

    driver = str(row["driver"]).strip().upper()

    distance_file = (
        session_dir
        / "telemetry_all_drivers"
        / "car"
        / f"{driver}_car_data_distance.csv"
    )

    if not distance_file.exists():
        result["distance_error"] = "DISTANCE_FILE_NOT_FOUND"
        return result

    result["distance_file_found"] = True

    try:
        df = pd.read_csv(distance_file)

        if "Distance" not in df.columns:
            result["distance_error"] = "DISTANCE_COLUMN_MISSING"
            return result

        distance = pd.to_numeric(
            df["Distance"], errors="coerce"
        ).dropna()

        if distance.empty:
            result["distance_error"] = "NO_VALID_DISTANCE_VALUES"
            return result

        result["distance_samples_actual"] = len(distance)
        result["distance_start_m"] = round(
            float(distance.iloc[0]), 3
        )
        result["distance_end_m"] = round(
            float(distance.iloc[-1]), 3
        )
        result["distance_span_actual_m"] = round(
            float(distance.max() - distance.min()), 3
        )

        result["distance_monotonic_actual"] = bool(
            distance.is_monotonic_increasing
        )

        result["distance_all_zero"] = bool(
            (distance == 0).all()
        )

    except Exception as exc:
        result["distance_error"] = str(exc)

    return result


def investigate_record(row):
    lap_time = safe_float(row.get("lap_time_seconds"))

    car_coverage = calculate_coverage(
        row.get("car_start_offset_s"),
        row.get("car_end_offset_s"),
        lap_time,
    )

    position_coverage = calculate_coverage(
        row.get("position_start_offset_s"),
        row.get("position_end_offset_s"),
        lap_time,
    )

    car_max_gap = safe_float(row.get("car_max_interval_s"))
    position_max_gap = safe_float(
        row.get("position_max_interval_s")
    )

    distance = inspect_distance_file(row)

    findings = []

    if car_coverage is not None and car_coverage < 99:
        findings.append("CAR_COVERAGE_INCOMPLETE")

    if position_coverage is not None and position_coverage < 99:
        findings.append("POSITION_COVERAGE_INCOMPLETE")

    if car_max_gap is not None and car_max_gap > 2:
        findings.append("CAR_SAMPLING_GAP")

    if position_max_gap is not None and position_max_gap > 2:
        findings.append("POSITION_SAMPLING_GAP")

    if distance["distance_all_zero"] is True:
        findings.append("DISTANCE_ALL_ZERO")

    if distance["distance_monotonic_actual"] is False:
        findings.append("DISTANCE_NOT_MONOTONIC")

    if distance["distance_error"]:
        findings.append(distance["distance_error"])

    return {
        "season": row["season"],
        "round": row["round"],
        "event": row["event"],
        "session": row["session"],
        "driver": row["driver"],
        "quality_result": row["quality_result"],
        "lap_number": row.get("lap_number"),
        "lap_time_seconds": lap_time,

        "car_start_offset_s": safe_float(
            row.get("car_start_offset_s")
        ),
        "car_end_offset_s": safe_float(
            row.get("car_end_offset_s")
        ),
        "car_coverage_pct": car_coverage,
        "car_max_gap_s": car_max_gap,
        "car_samples": row.get("car_samples"),

        "position_start_offset_s": safe_float(
            row.get("position_start_offset_s")
        ),
        "position_end_offset_s": safe_float(
            row.get("position_end_offset_s")
        ),
        "position_coverage_pct": position_coverage,
        "position_max_gap_s": position_max_gap,
        "position_samples": row.get("position_samples"),

        **distance,

        "findings": "; ".join(findings) if findings else "NONE",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Investigate partial F1 telemetry coverage"
    )

    parser.add_argument(
        "--season",
        type=int,
        default=2024,
    )

    args = parser.parse_args()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"V3 report not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "season",
        "round",
        "event",
        "session",
        "driver",
        "quality_result",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    partial_statuses = [
        "CAR_DATA_PARTIAL",
        "POSITION_DATA_PARTIAL",
    ]

    selected = df[
        (df["season"] == args.season)
        & (df["quality_result"].isin(partial_statuses))
    ].copy()

    print("\nPARTIAL TELEMETRY INVESTIGATION")
    print("=" * 70)
    print(f"Season: {args.season}")
    print(f"Records selected: {len(selected)}")

    if selected.empty:
        print("No partial telemetry records found.")
        return

    results = []

    for _, row in selected.iterrows():
        result = investigate_record(row)
        results.append(result)

        print(
            f"{result['event']} | {result['session']} | "
            f"{result['driver']} | "
            f"Car: {result['car_coverage_pct']}% | "
            f"Position: {result['position_coverage_pct']}%"
        )

    report = pd.DataFrame(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = (
        OUTPUT_DIR
        / f"partial_telemetry_investigation_{args.season}.csv"
    )

    json_path = (
        OUTPUT_DIR
        / f"partial_telemetry_investigation_{args.season}.json"
    )

    report.to_csv(csv_path, index=False)

    summary = {
        "season": args.season,
        "records_investigated": len(report),
        "car_coverage_incomplete": int(
            (report["car_coverage_pct"] < 99).sum()
        ),
        "position_coverage_incomplete": int(
            (report["position_coverage_pct"] < 99).sum()
        ),
        "distance_files_found": int(
            report["distance_file_found"].sum()
        ),
        "distance_errors": int(
            report["distance_error"].notna().sum()
        ),
        "records": report.where(
            pd.notna(report), None
        ).to_dict(orient="records"),
    }

    import json

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, default=str)

    print("\n" + "=" * 70)
    print("INVESTIGATION SUMMARY")
    print("=" * 70)
    print(f"Records investigated: {len(report)}")
    print(
        "Car coverage incomplete:",
        summary["car_coverage_incomplete"],
    )
    print(
        "Position coverage incomplete:",
        summary["position_coverage_incomplete"],
    )
    print(
        "Distance files found:",
        summary["distance_files_found"],
    )
    print(
        "Distance errors:",
        summary["distance_errors"],
    )

    print(f"\nCSV report: {csv_path}")
    print(f"JSON report: {json_path}")


if __name__ == "__main__":
    main()

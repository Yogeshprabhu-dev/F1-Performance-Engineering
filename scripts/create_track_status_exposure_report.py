from pathlib import Path
import json
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FEATURES_FILE = (
    ROOT / "data/processed/2024/features/"
    "lap_performance_features.csv"
)

TRACK_STATUS_FILE = (
    ROOT / "data/processed/2024/race_context/"
    "2024_R21_R_track_status.csv"
)

RACE_CONTROL_FILE = (
    ROOT / "data/processed/2024/race_context/"
    "2024_R21_R_race_control.csv"
)

OUTPUT_FILE = (
    ROOT / "reports/quality/"
    "2024_R21_R_track_status_exposure.json"
)

SESSION_T0 = pd.Timestamp("2024-11-03 14:38:02.746")


def main():

    print("Loading source datasets...")

    features = pd.read_csv(FEATURES_FILE, low_memory=False)

    features = features[
        (features["season"] == 2024)
        & (features["round"] == 21)
        & (features["session"] == "R")
    ].copy()

    if features.empty:
        raise ValueError("No São Paulo 2024 Race feature records found.")

    track = pd.read_csv(TRACK_STATUS_FILE)
    race_control = pd.read_csv(RACE_CONTROL_FILE)

    track["UTC_Time"] = pd.to_datetime(
        track["UTC_Time"], errors="coerce"
    )

    race_control["UTC_Time"] = pd.to_datetime(
        race_control["UTC_Time"], errors="coerce"
    )

    # Identify the official chequered flag.
    checkered_rows = race_control[
        race_control["Message"].astype(str).str.contains(
            "CHEQUERED FLAG", case=False, na=False
        )
    ]

    if len(checkered_rows) != 1:
        raise ValueError(
            f"Expected exactly one chequered flag, "
            f"found {len(checkered_rows)}."
        )

    checkered_time = checkered_rows.iloc[0]["UTC_Time"]

    if pd.isna(checkered_time):
        raise ValueError("Chequered flag timestamp is missing.")

    # Convert session-relative sector times to UTC.
    time_columns = [
        "LapStartTime",
        "Sector1SessionTime",
        "Sector2SessionTime",
        "Sector3SessionTime",
    ]

    for column in time_columns:
        features[column + "_UTC"] = (
            SESSION_T0
            + pd.to_timedelta(features[column], errors="coerce")
        )

    # Construct track-status intervals.
    track = (
        track.dropna(subset=["UTC_Time"])
        .sort_values("UTC_Time")
        .reset_index(drop=True)
    )

    if track.empty:
        raise ValueError("Track-status dataset is empty.")

    if track.iloc[-1]["UTC_Time"] >= checkered_time:
        raise ValueError(
            "Final track-status transition is not before "
            "the chequered flag."
        )

    track["EndUTC"] = track["UTC_Time"].shift(-1)
    track.loc[track.index[-1], "EndUTC"] = checkered_time

    if (track["EndUTC"] <= track["UTC_Time"]).any():
        raise ValueError("Invalid or non-positive track-status interval.")

    final_status = str(track.iloc[-1]["Message"])

    if final_status.lower() != "allclear":
        raise ValueError(
            f"Final observed state is {final_status}, not AllClear. "
            "Do not extend it automatically."
        )

    sector_definitions = [
        ("S1", "LapStartTime_UTC", "Sector1SessionTime_UTC"),
        ("S2", "Sector1SessionTime_UTC", "Sector2SessionTime_UTC"),
        ("S3", "Sector2SessionTime_UTC", "Sector3SessionTime_UTC"),
    ]

    results = {}

    print("\nCalculating sector exposure...")

    for sector_name, start_column, end_column in sector_definitions:

        exposure = {}
        valid_intervals = 0
        counted_intervals = 0
        clipped_count = 0
        post_race_count = 0
        expected_seconds = 0.0
        covered_seconds = 0.0

        for _, lap in features.iterrows():

            start = lap[start_column]
            end = lap[end_column]

            if pd.isna(start) or pd.isna(end) or end <= start:
                continue

            valid_intervals += 1

            if start >= checkered_time:
                post_race_count += 1
                continue

            if end > checkered_time:
                end = checkered_time
                clipped_count += 1

            if end <= start:
                continue

            counted_intervals += 1

            duration = (end - start).total_seconds()
            expected_seconds += duration

            for _, status in track.iterrows():

                status_start = status["UTC_Time"]
                status_end = status["EndUTC"]

                overlap_start = max(start, status_start)
                overlap_end = min(end, status_end)

                seconds = max(
                    0.0,
                    (overlap_end - overlap_start).total_seconds()
                )

                if seconds > 0:

                    code = str(int(status["Status"]))

                    exposure[code] = (
                        exposure.get(code, 0.0) + seconds
                    )

                    covered_seconds += seconds

        uncovered_seconds = expected_seconds - covered_seconds

        # Floating-point tolerance.
        validation_passed = abs(uncovered_seconds) < 0.01

        sector_result = {
            "valid_intervals": valid_intervals,
            "counted_intervals": counted_intervals,
            "clipped_at_chequered": clipped_count,
            "entirely_after_chequered": post_race_count,
            "exposure_seconds": {
                code: round(seconds, 3)
                for code, seconds in sorted(exposure.items())
            },
            "expected_duration_seconds": round(expected_seconds, 3),
            "covered_duration_seconds": round(covered_seconds, 3),
            "uncovered_duration_seconds": round(uncovered_seconds, 6),
            "validation_passed": validation_passed,
        }

        results[sector_name] = sector_result

        print(f"\n{sector_name}")
        print("Exposure:", sector_result["exposure_seconds"])
        print("Valid intervals:", valid_intervals)
        print("Clipped:", clipped_count)
        print("Entirely after race:", post_race_count)
        print("Uncovered seconds:", round(uncovered_seconds, 6))
        print("Validation:", "PASS" if validation_passed else "FAIL")

    all_passed = all(
        result["validation_passed"]
        for result in results.values()
    )

    report = {
        "project": "F1 Performance Engineering",
        "season": 2024,
        "round": 21,
        "event": "São Paulo Grand Prix",
        "session": "Race",
        "session_t0_utc": str(SESSION_T0),
        "chequered_flag_utc": str(checkered_time),
        "final_observed_track_status": final_status,
        "methodology": {
            "clock_conversion": (
                "UTC timestamp = session.t0_date + session-relative time"
            ),
            "status_intervals": (
                "Each observed track-status transition remains valid "
                "until the next transition."
            ),
            "final_interval": (
                "Final observed AllClear state bounded by the "
                "race-control chequered flag."
            ),
            "sector_overlap": (
                "Sector intervals are intersected with track-status "
                "intervals. Intervals are clipped at the chequered flag."
            ),
            "exposure_unit": (
                "Accumulated driver-sector seconds, not unique race-clock "
                "seconds."
            ),
        },
        "sectors": results,
        "overall_validation_passed": all_passed,
        "source_files_modified": False,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== FINAL REPORT ==========")
    print("Output:", OUTPUT_FILE.relative_to(ROOT))
    print("Overall validation:", "PASS" if all_passed else "FAIL")

    if not all_passed:
        raise RuntimeError(
            "Exposure validation failed. Review the uncovered durations."
        )

    print("\nReport generated successfully.")


if __name__ == "__main__":
    main()

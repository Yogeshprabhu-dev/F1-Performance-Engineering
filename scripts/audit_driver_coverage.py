
import argparse
from pathlib import Path

import pandas as pd

from src.utils.file_manager import ROOT


MANIFEST = ROOT / "data" / "manifests" / "season_collection_manifest.csv"
OUTPUT_DIR = ROOT / "reports" / "quality"


def resolve_path(value):
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def read_csv(path):
    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None


def is_deleted(value):
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


def analyze_session(row):
    results_path = resolve_path(row["results_file"])
    laps_path = resolve_path(row["laps_file"])

    results = read_csv(results_path)
    laps = read_csv(laps_path)

    session_dir = laps_path.parent.parent
    telemetry_dir = session_dir / "telemetry_all_drivers"

    metadata = read_csv(telemetry_dir / "lap_metadata.csv")
    statuses = read_csv(telemetry_dir / "driver_status.csv")

    if results is None or "Abbreviation" not in results.columns:
        raise ValueError(f"Invalid results file: {results_path}")

    if laps is None or "Driver" not in laps.columns:
        raise ValueError(f"Invalid lap timing file: {laps_path}")

    roster = sorted(
        set(results["Abbreviation"].dropna().astype(str))
    )

    if metadata is not None and "driver" in metadata.columns:
        metadata_by_driver = {
            str(r["driver"]): r
            for r in metadata.to_dict("records")
        }
    else:
        metadata_by_driver = {}

    if (
        statuses is not None
        and {"driver", "status"}.issubset(statuses.columns)
    ):
        status_by_driver = {
            str(r["driver"]): r
            for r in statuses.to_dict("records")
        }
    else:
        status_by_driver = {}

    driver_rows = []

    for driver in roster:
        driver_laps = laps[
            laps["Driver"].astype(str) == driver
        ]

        lap_count = len(driver_laps)

        if lap_count:
            timed_laps = driver_laps[
                driver_laps["LapTime"].notna()
            ]

            eligible_laps = timed_laps[
                ~timed_laps["Deleted"].apply(is_deleted)
            ]

            eligible_count = len(eligible_laps)
        else:
            eligible_count = 0

        metadata_record = metadata_by_driver.get(driver, {})
        status_record = status_by_driver.get(driver, {})

        collector_status = status_record.get("status", "")

        car_file = (
            telemetry_dir / "car" / f"{driver}_car_data.csv"
        )
        distance_file = (
            telemetry_dir / "car" /
            f"{driver}_car_data_distance.csv"
        )
        position_file = (
            telemetry_dir / "position" /
            f"{driver}_position_data.csv"
        )

        files_exist = all(
            p.exists()
            for p in [car_file, distance_file, position_file]
        )

        has_metadata = driver in metadata_by_driver

        if lap_count == 0:
            classification = "NO_LAP_DATA"
            reason = "Driver absent from lap timing records"

        elif eligible_count == 0:
            classification = "NO_VALID_LAP"
            reason = "Lap records exist but no timed non-deleted lap"

        elif collector_status == "ERROR":
            classification = "TECHNICAL_ERROR"
            reason = status_record.get("reason", "Collector error")

        elif collector_status == "NO_VALID_LAP":
            classification = "TECHNICAL_ERROR"
            reason = "Collector status conflicts with eligible lap data"

        elif files_exist and has_metadata:
            classification = "SUCCESS"
            reason = "Telemetry files and lap metadata available"

        else:
            classification = "MISSING_COLLECTION"
            missing = []

            if not car_file.exists():
                missing.append("car")
            if not distance_file.exists():
                missing.append("distance")
            if not position_file.exists():
                missing.append("position")
            if not has_metadata:
                missing.append("lap_metadata")

            reason = "Missing: " + ", ".join(missing)

        driver_rows.append({
            "season": int(row["season"]),
            "round": int(row["round"]),
            "event": row["event_name"],
            "session": row["session_code"],
            "driver": driver,
            "lap_records": lap_count,
            "eligible_timed_laps": eligible_count,
            "collector_status": collector_status,
            "classification": classification,
            "reason": reason,
        })

    return driver_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2024)
    args = parser.parse_args()

    manifest = pd.read_csv(MANIFEST)

    selected = manifest[
        (manifest["season"] == args.season)
        & (manifest["status"] == "SUCCESS")
    ]

    all_rows = []

    print(f"\n{args.season} DRIVER COVERAGE AUDIT")
    print(f"Sessions: {len(selected)}")
    print("=" * 75)

    for _, row in selected.iterrows():
        try:
            rows = analyze_session(row)
            all_rows.extend(rows)

            counts = pd.Series(
                [r["classification"] for r in rows]
            ).value_counts().to_dict()

            print(
                f"{row['event_name']} | {row['session_code']} | "
                f"Roster: {len(rows)} | "
                f"Success: {counts.get('SUCCESS', 0)} | "
                f"No lap data: {counts.get('NO_LAP_DATA', 0)} | "
                f"No valid lap: {counts.get('NO_VALID_LAP', 0)} | "
                f"Missing: {counts.get('MISSING_COLLECTION', 0)} | "
                f"Technical: {counts.get('TECHNICAL_ERROR', 0)}"
            )

        except Exception as exc:
            print(
                f"SESSION AUDIT ERROR | {row['event_name']} | "
                f"{row['session_code']} | {exc}"
            )

    report = pd.DataFrame(all_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    detail_path = (
        OUTPUT_DIR / f"driver_coverage_{args.season}.csv"
    )

    summary_path = (
        OUTPUT_DIR / f"driver_coverage_summary_{args.season}.csv"
    )

    report.to_csv(detail_path, index=False)

    if not report.empty:
        summary = (
            report.groupby(
                ["event", "session", "classification"]
            )
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
    else:
        summary = pd.DataFrame()

    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 75)
    print("OVERALL COVERAGE SUMMARY")
    print("=" * 75)

    if not report.empty:
        print(report["classification"].value_counts().to_string())

        print("\nTotal roster records:", len(report))
        print("Sessions audited:", len(selected))

        print("\nCoverage percentages:")
        print(
            (
                report["classification"]
                .value_counts(normalize=True) * 100
            ).round(2).to_string()
        )

    print(f"\nDetailed report: {detail_path}")
    print(f"Session summary: {summary_path}")


if __name__ == "__main__":
    main()


from pathlib import Path
import argparse
import pandas as pd

from src.utils.file_manager import ROOT


MANIFEST = ROOT / "data" / "manifests" / "season_collection_manifest.csv"

REQUIRED_COLUMNS = {
    "car": [
        "Date", "RPM", "Speed", "nGear",
        "Throttle", "Brake", "DRS", "Time"
    ],
    "distance": [
        "Date", "RPM", "Speed", "nGear",
        "Throttle", "Brake", "DRS", "Time", "Distance"
    ],
    "position": [
        "Date", "Status", "X", "Y", "Z", "Time"
    ],
}


def read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as exc:
        return None


def audit_session(row):
    laps_file = Path(row["laps_file"])
    session_dir = laps_file.parent.parent
    telemetry_dir = session_dir / "telemetry_all_drivers"

    result = {
        "season": row["season"],
        "event": row["event_name"],
        "session": row["session_code"],
        "status": row["status"],
        "drivers_checked": 0,
        "complete": 0,
        "no_valid_lap": 0,
        "incomplete": 0,
        "csv_errors": 0,
        "sample_errors": 0,
        "notes": [],
    }

    if not telemetry_dir.exists():
        result["notes"].append("Telemetry directory missing")
        result["incomplete"] += 1
        return result

    status_file = telemetry_dir / "driver_status.csv"
    metadata_file = telemetry_dir / "lap_metadata.csv"

    statuses = {}
    if status_file.exists():
        df = read_csv(status_file)
        if df is not None and {"driver", "status"}.issubset(df.columns):
            statuses = dict(zip(df["driver"], df["status"]))

    metadata_drivers = set()
    if metadata_file.exists():
        df = read_csv(metadata_file)
        if df is not None and "driver" in df.columns:
            metadata_drivers = set(df["driver"].dropna().astype(str))

    car_dir = telemetry_dir / "car"
    position_dir = telemetry_dir / "position"

    discovered = set(metadata_drivers) | set(statuses)

    if car_dir.exists():
        for file in car_dir.glob("*_car_data.csv"):
            discovered.add(file.name.replace("_car_data.csv", ""))

    if position_dir.exists():
        for file in position_dir.glob("*_position_data.csv"):
            discovered.add(file.name.replace("_position_data.csv", ""))

    result["drivers_checked"] = len(discovered)

    for driver in sorted(discovered):
        status = statuses.get(driver, "")

        if status == "NO_VALID_LAP":
            result["no_valid_lap"] += 1
            continue

        files = {
            "car": car_dir / f"{driver}_car_data.csv",
            "distance": car_dir / f"{driver}_car_data_distance.csv",
            "position": position_dir / f"{driver}_position_data.csv",
        }

        missing = [name for name, path in files.items() if not path.exists()]

        if missing:
            result["incomplete"] += 1
            result["notes"].append(
                f"{driver}: missing {', '.join(missing)}"
            )
            continue

        driver_ok = True

        for kind, path in files.items():
            df = read_csv(path)

            if df is None or df.empty:
                result["csv_errors"] += 1
                result["notes"].append(
                    f"{driver}: unreadable or empty {path.name}"
                )
                driver_ok = False
                continue

            missing_columns = set(REQUIRED_COLUMNS[kind]) - set(df.columns)

            if missing_columns:
                result["csv_errors"] += 1
                result["notes"].append(
                    f"{driver}: {path.name} missing columns "
                    f"{sorted(missing_columns)}"
                )
                driver_ok = False

            if "Time" in df.columns:
                times = pd.to_timedelta(df["Time"], errors="coerce")

                if times.isna().any():
                    result["sample_errors"] += 1
                    result["notes"].append(
                        f"{driver}: invalid Time values in {path.name}"
                    )
                    driver_ok = False
                elif not times.is_monotonic_increasing:
                    result["sample_errors"] += 1
                    result["notes"].append(
                        f"{driver}: non-increasing Time in {path.name}"
                    )
                    driver_ok = False

        if driver_ok:
            result["complete"] += 1
        else:
            result["incomplete"] += 1

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2024)
    args = parser.parse_args()

    if not MANIFEST.exists():
        print(f"Manifest not found: {MANIFEST}")
        return

    manifest = pd.read_csv(MANIFEST)
    manifest = manifest[
        (manifest["season"] == args.season)
        & (manifest["status"] == "SUCCESS")
    ]

    print(f"\nAuditing {args.season} telemetry")
    print(f"Successful manifest sessions: {len(manifest)}")
    print("=" * 75)

    results = []

    for _, row in manifest.iterrows():
        result = audit_session(row)
        results.append(result)

        print(
            f"{result['event']} | {result['session']} | "
            f"Complete: {result['complete']} | "
            f"No valid lap: {result['no_valid_lap']} | "
            f"Incomplete: {result['incomplete']}"
        )

    total_sessions = len(results)

    totals = {
        key: sum(item[key] for item in results)
        for key in [
            "drivers_checked",
            "complete",
            "no_valid_lap",
            "incomplete",
            "csv_errors",
            "sample_errors",
        ]
    }

    print("\n" + "=" * 75)
    print(f"{args.season} TELEMETRY AUDIT SUMMARY")
    print("=" * 75)
    print(f"Sessions audited:       {total_sessions}")
    print(f"Drivers checked:        {totals['drivers_checked']}")
    print(f"Complete collections:   {totals['complete']}")
    print(f"No valid lap:           {totals['no_valid_lap']}")
    print(f"Incomplete collections: {totals['incomplete']}")
    print(f"CSV errors:             {totals['csv_errors']}")
    print(f"Sample errors:          {totals['sample_errors']}")

    problem_sessions = [
        item for item in results
        if item["incomplete"] or item["csv_errors"] or item["sample_errors"]
    ]

    print(f"\nSessions with audit issues: {len(problem_sessions)}")

    for item in problem_sessions:
        print(f"\n{item['event']} | {item['session']}")
        for note in item["notes"]:
            print(f"  - {note}")

    output_dir = ROOT / "reports" / "quality"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"telemetry_audit_{args.season}.csv"
    pd.DataFrame(results).to_csv(output_file, index=False)

    print(f"\nAudit report saved: {output_file}")


if __name__ == "__main__":
    main()

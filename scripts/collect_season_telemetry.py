
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import fastf1
import pandas as pd

from src.utils.file_manager import ROOT
from src.utils.logger import setup_logger
from src.data_collection.fastf1_config import configure_fastf1


MANIFEST_FILE = ROOT / "data" / "manifests" / "season_collection_manifest.csv"
LOGGER = setup_logger("season_telemetry")


class NoValidLapError(Exception):
    """Raised when a driver has no usable timed lap."""


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Collect fastest-lap telemetry for every driver."
    )
    parser.add_argument("--season", type=int, choices=[2024, 2025])
    parser.add_argument("--event", type=str)
    parser.add_argument("--session", type=str)
    parser.add_argument(
        "--retry-no-valid-lap",
        action="store_true",
        help="Retry drivers previously classified as NO_VALID_LAP."
    )
    return parser.parse_args()


def load_manifest(args):
    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(MANIFEST_FILE)

    manifest = pd.read_csv(MANIFEST_FILE)

    required = {
        "season", "round", "event_name", "session_name",
        "session_code", "status", "laps_file"
    }

    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    manifest = manifest[
        manifest["status"].astype(str).str.upper() == "SUCCESS"
    ].copy()

    if args.season:
        manifest = manifest[manifest["season"] == args.season]

    if args.event:
        manifest = manifest[
            manifest["event_name"].astype(str).str.contains(
                args.event, case=False, regex=False
            )
        ]

    if args.session:
        manifest = manifest[
            manifest["session_code"].astype(str).str.upper()
            == args.session.upper()
        ]

    manifest = manifest.drop_duplicates(
        subset=["season", "round", "session_code"],
        keep="last"
    )

    return manifest.sort_values(
        ["season", "round", "session_code"]
    )


def get_output_directory(row):
    laps_path = Path(str(row["laps_file"]))

    if not laps_path.is_absolute():
        laps_path = ROOT / laps_path

    return laps_path.parent.parent / "telemetry_all_drivers"


def driver_files(output_dir, driver):
    return {
        "car": output_dir / "car" / f"{driver}_car_data.csv",
        "position": (
            output_dir / "position" / f"{driver}_position_data.csv"
        ),
        "distance": (
            output_dir / "car" / f"{driver}_car_data_distance.csv"
        ),
    }


def read_csv_if_exists(path):
    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except Exception:
        LOGGER.exception("Could not read CSV: %s", path)
        return pd.DataFrame()


def upsert_csv(path, row, key="driver"):
    existing = read_csv_if_exists(path)
    new_row = pd.DataFrame([row])

    if existing.empty:
        combined = new_row
    else:
        combined = pd.concat(
            [existing, new_row],
            ignore_index=True
        )

    if key in combined.columns:
        combined = combined.drop_duplicates(
            subset=[key],
            keep="last"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, index=False)


def save_driver_status(output_dir, driver, status, reason=""):
    status_file = output_dir / "driver_status.csv"

    row = {
        "driver": driver,
        "status": status,
        "reason": reason,
        "updated_at_utc": now_utc(),
    }

    upsert_csv(status_file, row)


def read_driver_status(output_dir):
    return read_csv_if_exists(
        output_dir / "driver_status.csv"
    )


def read_lap_metadata(output_dir):
    return read_csv_if_exists(
        output_dir / "lap_metadata.csv"
    )


def files_are_valid(output_dir, driver):
    files = driver_files(output_dir, driver)

    for path in files.values():
        if not path.exists() or path.stat().st_size == 0:
            return False

        try:
            sample = pd.read_csv(path, nrows=1)
            if sample.empty:
                return False
        except Exception:
            return False

    return True


def is_success_checkpoint(output_dir, driver, status_df, metadata_df):
    status_success = (
        not status_df.empty
        and "driver" in status_df.columns
        and "status" in status_df.columns
        and (
            (
                status_df["driver"].astype(str) == driver
            )
            & (
                status_df["status"].astype(str) == "SUCCESS"
            )
        ).any()
    )

    # Backward compatibility with the original Bahrain collection.
    metadata_success = (
        not metadata_df.empty
        and "driver" in metadata_df.columns
        and (
            metadata_df["driver"].astype(str) == driver
        ).any()
    )

    return (
        (status_success or metadata_success)
        and files_are_valid(output_dir, driver)
    )


def is_no_valid_lap_checkpoint(output_dir, driver, status_df):
    if status_df.empty:
        return False

    if not {"driver", "status"}.issubset(status_df.columns):
        return False

    return (
        (
            status_df["driver"].astype(str) == driver
        )
        & (
            status_df["status"].astype(str) == "NO_VALID_LAP"
        )
    ).any()


def save_lap_metadata(output_dir, metadata):
    upsert_csv(
        output_dir / "lap_metadata.csv",
        metadata
    )


def save_session_summary(output_dir, row):
    status_df = read_driver_status(output_dir)
    metadata_df = read_lap_metadata(output_dir)

    counts = {}

    if not status_df.empty and "status" in status_df.columns:
        counts = (
            status_df["status"]
            .value_counts()
            .to_dict()
        )

    summary = {
        "season": int(row["season"]),
        "round": int(row["round"]),
        "event": str(row["event_name"]),
        "session": str(row["session_name"]),
        "session_code": str(row["session_code"]),
        "updated_at_utc": now_utc(),
        "status_counts": counts,
        "successful_driver_metadata_records": len(metadata_df),
        "driver_status_file": "driver_status.csv",
        "lap_metadata_file": "lap_metadata.csv",
    }

    with open(
        output_dir / "collection_metadata_latest.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)


def select_fastest_valid_lap(session, driver):
    laps = session.laps[
        session.laps["Driver"] == driver
    ].copy()

    if laps.empty:
        raise NoValidLapError(
            f"No lap records available for {driver}"
        )

    valid = laps[laps["LapTime"].notna()].copy()

    if valid.empty:
        raise NoValidLapError(
            f"No timed laps available for {driver}"
        )

    if "Deleted" in valid.columns:
        deleted = (
            valid["Deleted"]
            .astype("boolean")
            .fillna(False)
        )
        valid = valid.loc[~deleted]

    if valid.empty:
        raise NoValidLapError(
            f"All timed laps are deleted for {driver}"
        )

    if "IsAccurate" in valid.columns:
        accurate = valid[
            valid["IsAccurate"].fillna(False)
        ]

        # Prefer accurate laps, but retain timed non-deleted laps
        # when FastF1 does not mark any lap as accurate.
        if not accurate.empty:
            valid = accurate

    return valid.loc[valid["LapTime"].idxmin()]


def collect_driver(session, driver, output_dir):
    lap = select_fastest_valid_lap(session, driver)

    car_data = lap.get_car_data().copy()
    position_data = lap.get_pos_data().copy()

    if car_data.empty:
        raise RuntimeError(
            f"No car telemetry available for {driver}"
        )

    if position_data.empty:
        raise RuntimeError(
            f"No position telemetry available for {driver}"
        )

    files = driver_files(output_dir, driver)

    files["car"].parent.mkdir(parents=True, exist_ok=True)
    files["position"].parent.mkdir(parents=True, exist_ok=True)

    car_data.to_csv(files["car"], index=False)
    position_data.to_csv(files["position"], index=False)

    distance_data = car_data.add_distance()
    distance_data.to_csv(files["distance"], index=False)

    return {
        "driver": driver,
        "driver_number": str(lap["DriverNumber"]),
        "team": str(lap["Team"]),
        "lap_number": int(lap["LapNumber"]),
        "lap_time_seconds": float(
            lap["LapTime"].total_seconds()
        ),
        "compound": str(lap["Compound"]),
        "tyre_life": (
            float(lap["TyreLife"])
            if pd.notna(lap["TyreLife"])
            else None
        ),
        "is_accurate": (
            bool(lap["IsAccurate"])
            if (
                "IsAccurate" in lap.index
                and pd.notna(lap["IsAccurate"])
            )
            else None
        ),
        "car_samples": len(car_data),
        "position_samples": len(position_data),
        "car_file": str(files["car"].relative_to(ROOT)),
        "position_file": str(files["position"].relative_to(ROOT)),
        "distance_file": str(files["distance"].relative_to(ROOT)),
    }


def process_session(row, retry_no_valid_lap=False):
    season = int(row["season"])
    round_number = int(row["round"])
    event_name = str(row["event_name"])
    session_code = str(row["session_code"])

    output_dir = get_output_directory(row)
    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info(
        "START | %s | %s | %s",
        season, event_name, session_code
    )

    session = fastf1.get_session(
        season,
        round_number,
        session_code
    )

    session.load(
        laps=True,
        telemetry=True,
        weather=False,
        messages=True
    )

    drivers = sorted(
        session.laps["Driver"].dropna().unique()
    )

    status_df = read_driver_status(output_dir)
    metadata_df = read_lap_metadata(output_dir)

    collected = 0
    skipped = 0
    no_valid_lap = 0
    errors = 0

    for driver in drivers:

        if is_success_checkpoint(
            output_dir, driver, status_df, metadata_df
        ):
            LOGGER.info("SKIP SUCCESS | %s", driver)
            skipped += 1
            continue

        if (
            not retry_no_valid_lap
            and is_no_valid_lap_checkpoint(
                output_dir, driver, status_df
            )
        ):
            LOGGER.info("SKIP NO_VALID_LAP | %s", driver)
            skipped += 1
            continue

        try:
            result = collect_driver(
                session,
                driver,
                output_dir
            )

            # Save successful lap metadata and checkpoint.
            save_lap_metadata(output_dir, result)

            save_driver_status(
                output_dir,
                driver,
                "SUCCESS"
            )

            collected += 1

            LOGGER.info(
                "SUCCESS | %s | Lap %s | %.3f sec",
                driver,
                result["lap_number"],
                result["lap_time_seconds"]
            )

        except NoValidLapError as error:
            save_driver_status(
                output_dir,
                driver,
                "NO_VALID_LAP",
                str(error)
            )

            no_valid_lap += 1

            LOGGER.warning(
                "NO_VALID_LAP | %s | %s",
                driver,
                error
            )

        except Exception as error:
            save_driver_status(
                output_dir,
                driver,
                "ERROR",
                str(error)
            )

            errors += 1

            LOGGER.exception(
                "ERROR | Driver: %s",
                driver
            )

    save_session_summary(output_dir, row)

    print("\n" + "=" * 55)
    print(f"{season} | {event_name} | {session_code}")
    print("Drivers discovered:", len(drivers))
    print("Newly collected:", collected)
    print("Already completed/skipped:", skipped)
    print("No valid lap:", no_valid_lap)
    print("Technical errors:", errors)
    print("Output:", output_dir)
    print("=" * 55)

    return collected, skipped, no_valid_lap, errors


def main():
    args = parse_arguments()

    print("Loading collection manifest...")

    manifest = load_manifest(args)

    if manifest.empty:
        print("No successful sessions matched the filters.")
        return

    print("Sessions selected:", len(manifest))

    configure_fastf1()

    totals = {
        "collected": 0,
        "skipped": 0,
        "no_valid_lap": 0,
        "errors": 0,
        "session_failures": 0,
    }

    for _, row in manifest.iterrows():
        try:
            collected, skipped, no_lap, errors = process_session(
                row,
                retry_no_valid_lap=args.retry_no_valid_lap
            )

            totals["collected"] += collected
            totals["skipped"] += skipped
            totals["no_valid_lap"] += no_lap
            totals["errors"] += errors

        except Exception:
            totals["session_failures"] += 1

            LOGGER.exception(
                "SESSION FAILED | %s | %s | %s",
                row["season"],
                row["event_name"],
                row["session_code"]
            )

    print("\n========== TELEMETRY COLLECTION SUMMARY ==========")
    print("Sessions selected:", len(manifest))
    print("New driver collections:", totals["collected"])
    print("Drivers skipped:", totals["skipped"])
    print("No valid lap:", totals["no_valid_lap"])
    print("Technical driver errors:", totals["errors"])
    print("Session failures:", totals["session_failures"])
    print("===================================================")


if __name__ == "__main__":
    main()

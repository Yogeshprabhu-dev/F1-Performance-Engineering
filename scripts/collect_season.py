
import argparse
import json
import re
import time
from datetime import datetime, timezone

import fastf1
import pandas as pd

from src.utils.file_manager import ROOT, load_settings, ensure_directories
from src.utils.logger import setup_logger
from src.data_collection.fastf1_config import configure_fastf1


LOGGER = setup_logger("season_collection")

MANIFEST_COLUMNS = [
    "season",
    "round",
    "event_name",
    "session_name",
    "session_code",
    "status",
    "error",
    "collection_timestamp_utc",
    "result_records",
    "lap_records",
    "result_driver_count",
    "lap_driver_count",
    "results_file",
    "laps_file",
]

SESSION_CODES = {
    "practice 1": "FP1",
    "practice 2": "FP2",
    "practice 3": "FP3",
    "qualifying": "Q",
    "sprint qualifying": "SQ",
    "sprint shootout": "SQ",
    "sprint": "S",
    "race": "R",
}


def safe_name(value):
    """Convert an event or session name into a safe folder name."""
    value = re.sub(r"[^\w\s-]", "", str(value))
    return re.sub(r"[\s-]+", "_", value.strip()).lower()


def get_session_code(schedule_name):
    """Translate a FastF1 schedule session name into a standard code."""
    return SESSION_CODES.get(str(schedule_name).strip().lower())


def get_event_sessions(event):
    """Get all supported sessions listed in a FastF1 event schedule row."""
    sessions = []

    for number in range(1, 6):
        column = f"Session{number}"

        if column not in event.index:
            continue

        name = event[column]

        if pd.isna(name) or not str(name).strip():
            continue

        code = get_session_code(name)

        if code:
            sessions.append({
                "name": str(name).strip(),
                "code": code,
            })

    return sessions


def get_output_directory(year, round_number, event_name, session_name):
    """Build the standard output directory for a session."""
    event_folder = f"{round_number:02d}_{safe_name(event_name)}"

    return (
        ROOT
        / "data"
        / "raw"
        / str(year)
        / event_folder
        / safe_name(session_name)
        / "collection_v2"
    )


def csv_has_records(file_path):
    """Check that a CSV exists, is readable and contains data."""
    try:
        if not file_path.is_file() or file_path.stat().st_size == 0:
            return False

        data = pd.read_csv(file_path, nrows=1)

        return not data.empty

    except Exception:
        return False


def is_session_complete(manifest, year, round_number, code):
    """
    Skip a session only when its latest manifest record is successful
    and both output CSV files are present, readable and non-empty.
    """
    if manifest.empty:
        return False

    required_columns = {
        "season",
        "round",
        "session_code",
        "status",
        "results_file",
        "laps_file",
    }

    if not required_columns.issubset(manifest.columns):
        return False

    matching = manifest[
        (manifest["season"].astype(str) == str(year))
        & (manifest["round"].astype(str) == str(round_number))
        & (manifest["session_code"].astype(str) == str(code))
    ]

    if matching.empty:
        return False

    latest = matching.iloc[-1]

    if str(latest.get("status", "")).upper() != "SUCCESS":
        return False

    results_value = latest.get("results_file")
    laps_value = latest.get("laps_file")

    if pd.isna(results_value) or pd.isna(laps_value):
        return False

    results_path = ROOT / str(results_value)
    laps_path = ROOT / str(laps_value)

    return (
        csv_has_records(results_path)
        and csv_has_records(laps_path)
    )


def save_session_data(
    session,
    year,
    round_number,
    event_name,
    session_name,
    session_code,
):
    """Load and save results, lap timing and session metadata."""

    output_dir = get_output_directory(
        year,
        round_number,
        event_name,
        session_name,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info(
        "Loading %s | %s | %s",
        year,
        event_name,
        session_name,
    )

    session.load(
        laps=True,
        telemetry=False,
        weather=False,
        messages=False,
    )

    results = session.results
    laps = session.laps

    if results is None or results.empty:
        raise RuntimeError("Session returned no driver results.")

    if laps is None or laps.empty:
        raise RuntimeError("Session returned no lap records.")

    results_file = output_dir / "driver_results.csv"
    laps_file = output_dir / "lap_timing.csv"
    metadata_file = output_dir / "session_metadata.json"

    # Save the collected data.
    results.to_csv(results_file, index=False)
    laps.to_csv(laps_file, index=False)

    result_driver_count = (
        int(results["Abbreviation"].nunique())
        if "Abbreviation" in results.columns
        else 0
    )

    lap_driver_count = (
        int(laps["Driver"].nunique())
        if "Driver" in laps.columns
        else 0
    )

    metadata = {
        "season": int(year),
        "round": int(round_number),
        "event_name": str(event_name),
        "session_name": str(session_name),
        "session_code": str(session_code),
        "collection_timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "result_records": int(len(results)),
        "lap_records": int(len(laps)),
        "result_driver_count": result_driver_count,
        "lap_driver_count": lap_driver_count,
        "results_file": str(results_file.relative_to(ROOT)),
        "laps_file": str(laps_file.relative_to(ROOT)),
        "status": "SUCCESS",
    }

    with open(metadata_file, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    LOGGER.info(
        "SUCCESS | %s | %s | %s drivers | %s laps",
        event_name,
        session_name,
        result_driver_count,
        len(laps),
    )

    return metadata


def collect_session(
    year,
    round_number,
    event_name,
    session_name,
    code,
):
    """Collect one session and return a success or failure record."""

    record = {
        "season": int(year),
        "round": int(round_number),
        "event_name": str(event_name),
        "session_name": str(session_name),
        "session_code": str(code),
        "status": "FAILED",
        "error": None,
    }

    try:
        session = fastf1.get_session(
            year,
            round_number,
            code,
        )

        metadata = save_session_data(
            session=session,
            year=year,
            round_number=round_number,
            event_name=event_name,
            session_name=session_name,
            session_code=code,
        )

        record.update(metadata)

    except Exception as error:
        record["error"] = str(error)

        LOGGER.exception(
            "FAILED | %s | %s | %s",
            year,
            event_name,
            session_name,
        )

    return record


def load_existing_manifest(manifest_file):
    """Load the existing manifest without discarding previous records."""

    if not manifest_file.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    try:
        manifest = pd.read_csv(manifest_file)

        for column in MANIFEST_COLUMNS:
            if column not in manifest.columns:
                manifest[column] = None

        return manifest

    except Exception:
        LOGGER.exception("Could not read the existing manifest.")
        raise RuntimeError(
            "Manifest could not be read. Fix or back it up before collecting."
        )


def save_manifest(manifest_file, existing_manifest, new_records):
    """Merge new records with existing records and save the manifest."""

    if new_records:
        new_manifest = pd.DataFrame(new_records)
    else:
        new_manifest = pd.DataFrame(columns=MANIFEST_COLUMNS)

    combined = pd.concat(
        [existing_manifest, new_manifest],
        ignore_index=True,
    )

    for column in MANIFEST_COLUMNS:
        if column not in combined.columns:
            combined[column] = None

    combined = combined[MANIFEST_COLUMNS]

    if not combined.empty:
        combined = combined.drop_duplicates(
            subset=[
                "season",
                "round",
                "session_code",
            ],
            keep="last",
        )

        combined = combined.sort_values(
            by=["season", "round", "session_code"],
            kind="stable",
        )

    manifest_file.parent.mkdir(parents=True, exist_ok=True)

    combined.to_csv(
        manifest_file,
        index=False,
    )

    return combined


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Collect F1 season results and lap timing "
            "with resume support."
        )
    )

    parser.add_argument(
        "--season",
        type=int,
        help="Season year, for example 2024.",
    )

    parser.add_argument(
        "--event",
        type=str,
        help="Optional event name, for example Bahrain Grand Prix.",
    )

    parser.add_argument(
        "--session",
        type=str,
        help="Optional session code, for example Q, R, FP1 or SQ.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Recollect sessions even when successful data already exists.",
    )

    args = parser.parse_args()

    settings = load_settings()

    ensure_directories(settings)
    configure_fastf1()

    seasons = (
        [args.season]
        if args.season
        else settings["seasons"]
    )

    manifest_file = (
        ROOT
        / "data"
        / "manifests"
        / "season_collection_manifest.csv"
    )

    existing_manifest = load_existing_manifest(manifest_file)

    LOGGER.info(
        "Existing manifest records: %s",
        len(existing_manifest),
    )

    if args.force:
        LOGGER.warning(
            "FORCE MODE ENABLED: existing session files may be overwritten."
        )

    all_records = []

    skipped_count = 0

    for year in seasons:

        LOGGER.info(
            "========== STARTING SEASON %s ==========",
            year,
        )

        try:
            schedule = fastf1.get_event_schedule(
                year,
                include_testing=False,
            )

        except Exception:
            LOGGER.exception(
                "Could not retrieve event schedule for %s",
                year,
            )
            continue

        if args.event:
            schedule = schedule[
                schedule["EventName"].str.contains(
                    args.event,
                    case=False,
                    na=False,
                )
            ]

        if schedule.empty:
            LOGGER.warning(
                "No events found for season %s with the supplied filters.",
                year,
            )
            continue

        for _, event in schedule.iterrows():

            round_number = int(event["RoundNumber"])
            event_name = str(event["EventName"])

            sessions = get_event_sessions(event)

            if args.session:
                requested_code = args.session.upper()

                sessions = [
                    item
                    for item in sessions
                    if item["code"] == requested_code
                ]

            LOGGER.info(
                "Event: %s | Round: %s | Sessions: %s",
                event_name,
                round_number,
                len(sessions),
            )

            for item in sessions:

                code = item["code"]
                session_name = item["name"]

                if not args.force and is_session_complete(
                    existing_manifest,
                    year,
                    round_number,
                    code,
                ):
                    LOGGER.info(
                        "SKIPPING | %s | %s | Already collected successfully",
                        event_name,
                        session_name,
                    )

                    skipped_count += 1
                    continue

                record = collect_session(
                    year=year,
                    round_number=round_number,
                    event_name=event_name,
                    session_name=session_name,
                    code=code,
                )

                all_records.append(record)

                # Save after every attempted session.
                # This protects progress if a later session fails.
                existing_manifest = save_manifest(
                    manifest_file,
                    existing_manifest,
                    [record],
                )

                time.sleep(1)

    successful = sum(
        1
        for item in all_records
        if item["status"] == "SUCCESS"
    )

    failed = sum(
        1
        for item in all_records
        if item["status"] == "FAILED"
    )

    print("\n========== COLLECTION SUMMARY ==========")
    print("Seasons:", seasons)
    print("Sessions attempted:", len(all_records))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Skipped:", skipped_count)
    print("Manifest:", manifest_file)

    LOGGER.info(
        "COLLECTION FINISHED | Successful: %s | Failed: %s | Skipped: %s",
        successful,
        failed,
        skipped_count,
    )


if __name__ == "__main__":
    main()


import json
import time
from datetime import datetime, timezone

import fastf1
import pandas as pd

from src.utils.file_manager import ROOT
from src.utils.logger import setup_logger
from src.data_collection.fastf1_config import configure_fastf1


YEAR = 2024
ROUND = 1
SESSION_TYPE = "Q"

EVENT_NAME = "Bahrain Grand Prix"

OUTPUT_DIR = (
    ROOT
    / "data"
    / "raw"
    / str(YEAR)
    / "01_Bahrain_Grand_Prix"
    / "Qualifying"
    / "telemetry_all_drivers"
)

CAR_DIR = OUTPUT_DIR / "car"
POSITION_DIR = OUTPUT_DIR / "position"

LOGGER = setup_logger("all_driver_telemetry")


def select_fastest_valid_lap(session, driver):
    """Select the fastest valid lap for one driver."""

    driver_laps = session.laps.pick_driver(driver).copy()

    if driver_laps.empty:
        raise ValueError(f"No laps found for {driver}")

    valid = driver_laps[
        driver_laps["LapTime"].notna()
    ].copy()

    if "IsAccurate" in valid.columns:
        accurate = valid[
            valid["IsAccurate"].fillna(False)
        ]

        if not accurate.empty:
            valid = accurate

    if "Deleted" in valid.columns:
        valid = valid[
            ~valid["Deleted"].fillna(False)
        ]

    if valid.empty:
        raise ValueError(
            f"No valid non-deleted laps available for {driver}"
        )

    fastest_index = valid["LapTime"].idxmin()

    return valid.loc[fastest_index]


def collect_driver(session, driver):
    """Collect car and position telemetry for one driver's fastest lap."""

    LOGGER.info("Processing driver: %s", driver)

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

    # Preserve original telemetry and add derived distance separately.
    car_file = CAR_DIR / f"{driver}_car_data.csv"
    position_file = POSITION_DIR / f"{driver}_position_data.csv"

    car_data.to_csv(car_file, index=False)
    position_data.to_csv(position_file, index=False)

    distance_data = car_data.add_distance()

    distance_file = (
        CAR_DIR / f"{driver}_car_data_distance.csv"
    )

    distance_data.to_csv(distance_file, index=False)

    lap_time_seconds = lap["LapTime"].total_seconds()

    metadata = {
        "driver": driver,
        "driver_number": str(lap["DriverNumber"]),
        "team": str(lap["Team"]),
        "lap_number": int(lap["LapNumber"]),
        "lap_time_seconds": float(lap_time_seconds),
        "compound": str(lap["Compound"]),
        "tyre_life": (
            float(lap["TyreLife"])
            if pd.notna(lap["TyreLife"])
            else None
        ),
        "is_accurate": (
            bool(lap["IsAccurate"])
            if "IsAccurate" in lap.index
            and pd.notna(lap["IsAccurate"])
            else None
        ),
        "car_samples": int(len(car_data)),
        "position_samples": int(len(position_data)),
        "car_file": str(car_file.relative_to(ROOT)),
        "position_file": str(position_file.relative_to(ROOT)),
        "distance_file": str(distance_file.relative_to(ROOT)),
    }

    LOGGER.info(
        "SUCCESS | %s | Lap %s | %.3f seconds | Car: %s | Position: %s",
        driver,
        lap["LapNumber"],
        lap_time_seconds,
        len(car_data),
        len(position_data),
    )

    return metadata


def main():

    LOGGER.info(
        "Starting all-driver telemetry collection: %s %s",
        YEAR,
        EVENT_NAME,
    )

    configure_fastf1()

    CAR_DIR.mkdir(parents=True, exist_ok=True)
    POSITION_DIR.mkdir(parents=True, exist_ok=True)

    session = fastf1.get_session(
        YEAR,
        ROUND,
        SESSION_TYPE,
    )

    session.load(
        laps=True,
        telemetry=True,
        weather=False,
        messages=False,
    )

    drivers = sorted(
        session.laps["Driver"].dropna().unique()
    )

    LOGGER.info("Drivers discovered: %s", len(drivers))

    results = []
    failures = []

    for driver in drivers:

        try:
            result = collect_driver(session, driver)
            results.append(result)

        except Exception as error:

            LOGGER.exception(
                "FAILED | Driver: %s",
                driver,
            )

            failures.append({
                "driver": driver,
                "error": str(error),
            })

    metadata = {
        "season": YEAR,
        "round": ROUND,
        "event": EVENT_NAME,
        "session": "Qualifying",
        "session_code": SESSION_TYPE,
        "collection_timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "selection_method": "Fastest valid lap per driver",
        "drivers_discovered": len(drivers),
        "drivers_collected": len(results),
        "drivers_failed": len(failures),
        "drivers": results,
        "failures": failures,
    }

    metadata_file = OUTPUT_DIR / "collection_metadata.json"

    with open(metadata_file, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    if results:
        metadata_df = pd.DataFrame(results)

        metadata_df.to_csv(
            OUTPUT_DIR / "lap_metadata.csv",
            index=False,
        )

    print("\n========== TELEMETRY COLLECTION SUMMARY ==========")
    print("Season:", YEAR)
    print("Event:", EVENT_NAME)
    print("Session:", "Qualifying")
    print("Drivers discovered:", len(drivers))
    print("Drivers collected:", len(results))
    print("Drivers failed:", len(failures))
    print("Car telemetry files:", len(results))
    print("Position telemetry files:", len(results))
    print("Metadata:", metadata_file)

    if failures:
        print("\nFAILED DRIVERS:")

        for failure in failures:
            print(failure["driver"], ":", failure["error"])

    LOGGER.info(
        "COLLECTION FINISHED | Successful: %s | Failed: %s",
        len(results),
        len(failures),
    )


if __name__ == "__main__":
    main()

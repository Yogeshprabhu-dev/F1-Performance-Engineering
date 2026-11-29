
import json
import pandas as pd
import fastf1

from src.utils.file_manager import ROOT
from src.utils.logger import setup_logger
from src.data_collection.fastf1_config import configure_fastf1


YEAR = 2024
ROUND = 1
SESSION_TYPE = "Q"

DRIVERS = ["VER", "LEC"]


def find_q3_lap(session, driver):
    driver_result = session.results[
        session.results["Abbreviation"] == driver
    ]

    if driver_result.empty:
        raise ValueError(f"Driver {driver} not found.")

    target_time = driver_result.iloc[0]["Q3"]

    if pd.isna(target_time):
        raise ValueError(f"No Q3 time available for {driver}.")

    driver_laps = session.laps.pick_driver(driver)

    valid_laps = driver_laps[
        driver_laps["LapTime"].notna()
    ].copy()

    if valid_laps.empty:
        raise ValueError(f"No valid laps found for {driver}.")

    differences = (
        valid_laps["LapTime"] - target_time
    ).abs().dt.total_seconds()

    best_index = differences.idxmin()
    difference = float(differences.loc[best_index])

    if difference > 0.05:
        raise ValueError(
            f"Could not confidently match Q3 lap for {driver}. "
            f"Closest difference: {difference:.4f} seconds"
        )

    lap = valid_laps.loc[best_index]

    return lap, target_time, difference


def main():
    logger = setup_logger("telemetry_collection")

    configure_fastf1()

    logger.info("Loading Bahrain 2024 qualifying with telemetry")

    session = fastf1.get_session(
        YEAR,
        ROUND,
        SESSION_TYPE
    )

    session.load(
        telemetry=True,
        weather=False,
        messages=False
    )

    raw_dir = (
        ROOT / "data" / "raw" / "2024"
        / "01_Bahrain_Grand_Prix"
        / "Qualifying" / "telemetry"
    )

    processed_dir = (
        ROOT / "data" / "processed" / "2024"
        / "01_Bahrain_Grand_Prix"
        / "Qualifying" / "telemetry"
    )

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "season": YEAR,
        "event": "Bahrain Grand Prix",
        "session": "Qualifying",
        "drivers": {}
    }

    for driver in DRIVERS:
        logger.info("Processing driver: %s", driver)

        lap, target_time, difference = find_q3_lap(
            session,
            driver
        )

        # Extract original car telemetry.
        raw_telemetry = lap.get_car_data()

        if raw_telemetry.empty:
            raise RuntimeError(
                f"No car telemetry found for {driver}"
            )

        # Save original telemetry without derived distance.
        raw_file = raw_dir / f"{driver}_car_data.csv"

        raw_telemetry.to_csv(
            raw_file,
            index=False
        )

        # Calculate distance for engineering comparison.
        distance_telemetry = raw_telemetry.add_distance()

        processed_file = (
            processed_dir / f"{driver}_car_data_distance.csv"
        )

        distance_telemetry.to_csv(
            processed_file,
            index=False
        )

        lap_time_seconds = lap["LapTime"].total_seconds()

        metadata["drivers"][driver] = {
            "lap_number": int(lap["LapNumber"]),
            "target_q3_time_seconds": target_time.total_seconds(),
            "selected_lap_time_seconds": lap_time_seconds,
            "matching_difference_seconds": difference,
            "compound": str(lap["Compound"]),
            "tyre_life": float(lap["TyreLife"]),
            "telemetry_samples": int(len(raw_telemetry)),
            "raw_file": str(raw_file.relative_to(ROOT)),
            "processed_file": str(processed_file.relative_to(ROOT))
        }

        logger.info(
            "%s | Lap %s | %.3f seconds | %s samples",
            driver,
            lap["LapNumber"],
            lap_time_seconds,
            len(raw_telemetry)
        )

    metadata_file = processed_dir / "comparison_metadata.json"

    with open(metadata_file, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n========== TELEMETRY COLLECTION SUMMARY ==========\n")

    for driver, details in metadata["drivers"].items():
        print(f"\nDriver: {driver}")
        print("Lap number:", details["lap_number"])
        print(
            "Lap time:",
            round(details["selected_lap_time_seconds"], 3),
            "seconds"
        )
        print("Tyre:", details["compound"])
        print("Telemetry samples:", details["telemetry_samples"])
        print("Raw file:", details["raw_file"])
        print("Processed file:", details["processed_file"])

    logger.info("Telemetry collection completed successfully")


if __name__ == "__main__":
    main()

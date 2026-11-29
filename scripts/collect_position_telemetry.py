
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


def select_q3_lap(session, driver):
    result = session.results[
        session.results["Abbreviation"] == driver
    ]

    if result.empty or pd.isna(result.iloc[0]["Q3"]):
        raise ValueError(f"Q3 result unavailable for {driver}")

    target_time = result.iloc[0]["Q3"]

    laps = session.laps.pick_drivers([driver])
    valid_laps = laps[laps["LapTime"].notna()].copy()

    differences = (
        valid_laps["LapTime"] - target_time
    ).abs().dt.total_seconds()

    best_index = differences.idxmin()

    if differences.loc[best_index] > 0.05:
        raise ValueError(f"Could not match Q3 lap for {driver}")

    return valid_laps.loc[best_index]


def main():
    logger = setup_logger("position_telemetry")

    configure_fastf1()

    logger.info("Loading Bahrain 2024 qualifying")

    session = fastf1.get_session(YEAR, ROUND, SESSION_TYPE)

    session.load(
        telemetry=True,
        weather=False,
        messages=False
    )

    output_dir = (
        ROOT / "data" / "processed" / "2024"
        / "01_Bahrain_Grand_Prix"
        / "Qualifying" / "position_telemetry"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "season": YEAR,
        "event": "Bahrain Grand Prix",
        "session": "Qualifying",
        "drivers": {}
    }

    for driver in DRIVERS:
        logger.info("Collecting merged telemetry for %s", driver)

        lap = select_q3_lap(session, driver)

        # Merges car and position telemetry.
        # FastF1 interpolates channels onto a common timeline.
        telemetry = lap.get_telemetry()

        required = ["X", "Y", "Z", "Speed", "Throttle", "Brake"]

        missing = [
            column for column in required
            if column not in telemetry.columns
        ]

        if missing:
            raise ValueError(
                f"{driver}: missing merged telemetry columns {missing}"
            )

        if telemetry[["X", "Y"]].isna().any().any():
            raise ValueError(f"{driver}: missing track coordinates")

        output_file = output_dir / f"{driver}_merged_telemetry.csv"

        telemetry.to_csv(output_file, index=False)

        metadata["drivers"][driver] = {
            "lap_number": int(lap["LapNumber"]),
            "lap_time_seconds": float(
                lap["LapTime"].total_seconds()
            ),
            "samples": int(len(telemetry)),
            "columns": list(telemetry.columns),
            "x_min": float(telemetry["X"].min()),
            "x_max": float(telemetry["X"].max()),
            "y_min": float(telemetry["Y"].min()),
            "y_max": float(telemetry["Y"].max()),
            "file": str(output_file.relative_to(ROOT))
        }

        logger.info(
            "%s: %s samples saved",
            driver,
            len(telemetry)
        )

    metadata_file = output_dir / "position_metadata.json"

    with open(metadata_file, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n========== POSITION TELEMETRY SUMMARY ==========\n")

    for driver, details in metadata["drivers"].items():
        print(f"\n{driver}")
        print("Lap:", details["lap_number"])
        print("Lap time:", details["lap_time_seconds"])
        print("Samples:", details["samples"])
        print("X range:", details["x_min"], "to", details["x_max"])
        print("Y range:", details["y_min"], "to", details["y_max"])
        print("File:", details["file"])

    logger.info("Position telemetry collection completed")


if __name__ == "__main__":
    main()

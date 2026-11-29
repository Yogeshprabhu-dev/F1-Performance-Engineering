
import json

import fastf1

from src.utils.file_manager import ROOT
from src.utils.logger import setup_logger
from src.data_collection.fastf1_config import configure_fastf1


def main():
    logger = setup_logger("bahrain_qualifying")

    year = 2024
    event_round = 1
    session_type = "Q"

    logger.info("Configuring project FastF1 cache")
    configure_fastf1()

    logger.info("Requesting Bahrain 2024 Qualifying session")

    try:
        session = fastf1.get_session(
            year,
            event_round,
            session_type
        )

        logger.info("Session object created")
        logger.info("Loading session timing data")

        # Load timing and weather, but not full car telemetry.
        session.load(
            telemetry=False,
            weather=True,
            messages=False
        )

        results = session.results
        laps = session.laps

        if results.empty:
            raise RuntimeError("No driver results were returned.")

        if laps.empty:
            raise RuntimeError("No lap timing data was returned.")

        logger.info("Session loaded successfully")
        logger.info("Event: %s", session.event["EventName"])
        logger.info("Session: %s", session.name)
        logger.info("Drivers found: %s", len(results))
        logger.info("Lap records found: %s", len(laps))

        print("\n========== SESSION INFORMATION ==========\n")
        print("Season:", year)
        print("Event:", session.event["EventName"])
        print("Location:", session.event["Location"])
        print("Session:", session.name)
        print("Date:", session.date)

        result_columns = [
            "Abbreviation",
            "TeamName",
            "Position",
            "Q1",
            "Q2",
            "Q3"
        ]

        result_columns = [
            col for col in result_columns
            if col in results.columns
        ]

        print("\n========== QUALIFYING RESULTS ==========\n")
        print(results[result_columns].to_string(index=False))

        lap_columns = [
            "Driver",
            "LapNumber",
            "LapTime",
            "Sector1Time",
            "Sector2Time",
            "Sector3Time",
            "Compound",
            "TyreLife"
        ]

        lap_columns = [
            col for col in lap_columns
            if col in laps.columns
        ]

        print("\n========== LAP DATA SAMPLE ==========\n")
        print(laps[lap_columns].head(15).to_string(index=False))

        output_dir = (
            ROOT
            / "data"
            / "raw"
            / "2024"
            / "01_Bahrain_Grand_Prix"
            / "Qualifying"
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        results.to_csv(
            output_dir / "driver_results.csv",
            index=False
        )

        laps.to_csv(
            output_dir / "lap_timing.csv",
            index=False
        )

        metadata = {
            "season": year,
            "round": event_round,
            "event": str(session.event["EventName"]),
            "location": str(session.event["Location"]),
            "session": str(session.name),
            "date": str(session.date),
            "fastf1_version": fastf1.__version__,
            "driver_count": int(len(results)),
            "lap_record_count": int(len(laps)),
            "telemetry_loaded": False,
            "files": [
                "driver_results.csv",
                "lap_timing.csv"
            ]
        }

        with open(
            output_dir / "session_metadata.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(metadata, file, indent=4)

        logger.info("Results and lap timing saved")
        logger.info("Output directory: %s", output_dir)
        logger.info("Bahrain qualifying inspection completed")

    except Exception:
        logger.exception("Bahrain qualifying inspection failed")
        raise


if __name__ == "__main__":
    main()

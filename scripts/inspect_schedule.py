
from pathlib import Path

import fastf1

from src.utils.file_manager import ROOT
from src.utils.logger import setup_logger


def main():
    logger = setup_logger("f1_schedule")

    year = 2024

    logger.info("Loading %s F1 event schedule", year)

    try:
        schedule = fastf1.get_event_schedule(
            year,
            include_testing=False
        )

        if schedule.empty:
            raise RuntimeError("The event schedule is empty.")

        logger.info("Successfully retrieved event schedule")
        logger.info("Total events found: %s", len(schedule))

        columns = [
            "RoundNumber",
            "EventName",
            "Country",
            "Location",
            "EventDate",
            "EventFormat",
        ]

        available_columns = [
            column for column in columns
            if column in schedule.columns
        ]

        print("\n========== 2024 F1 EVENT SCHEDULE ==========\n")
        print(schedule[available_columns].to_string(index=False))

        bahrain = schedule[
            schedule["EventName"].str.contains(
                "Bahrain",
                case=False,
                na=False
            )
        ]

        if bahrain.empty:
            raise RuntimeError("Bahrain Grand Prix was not found.")

        print("\n========== BAHRAIN GRAND PRIX ==========\n")
        print(bahrain[available_columns].to_string(index=False))

        output_dir = ROOT / "data" / "manifests"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / "2024_event_schedule.csv"

        schedule.to_csv(output_file, index=False)

        logger.info("Schedule saved to: %s", output_file)
        logger.info("Schedule inspection completed successfully")

    except Exception:
        logger.exception("Schedule inspection failed")
        raise


if __name__ == "__main__":
    main()

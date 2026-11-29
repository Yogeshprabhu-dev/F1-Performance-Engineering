
import json
import pandas as pd

from src.utils.file_manager import ROOT
from src.utils.logger import setup_logger


def main():
    logger = setup_logger("dataset_validation")

    data_dir = (
        ROOT / "data" / "raw" / "2024"
        / "01_Bahrain_Grand_Prix" / "Qualifying"
    )

    results_file = data_dir / "driver_results.csv"
    laps_file = data_dir / "lap_timing.csv"
    metadata_file = data_dir / "session_metadata.json"

    logger.info("Starting Bahrain dataset validation")

    # Check required files
    for file_path in [results_file, laps_file, metadata_file]:
        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

    results = pd.read_csv(results_file)
    laps = pd.read_csv(laps_file)

    with open(metadata_file, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    # Required column checks
    required_result_columns = [
        "Abbreviation", "TeamName", "Position", "Q1", "Q2", "Q3"
    ]

    required_lap_columns = [
        "Driver", "LapNumber", "LapTime",
        "Sector1Time", "Sector2Time", "Sector3Time",
        "Compound", "TyreLife"
    ]

    missing_result_columns = [
        col for col in required_result_columns
        if col not in results.columns
    ]

    missing_lap_columns = [
        col for col in required_lap_columns
        if col not in laps.columns
    ]

    if missing_result_columns or missing_lap_columns:
        raise ValueError(
            f"Missing result columns: {missing_result_columns}\n"
            f"Missing lap columns: {missing_lap_columns}"
        )

    # Basic integrity checks
    duplicate_drivers = results["Abbreviation"].duplicated().sum()
    duplicate_positions = results["Position"].duplicated().sum()

    if results["Abbreviation"].isna().any():
        raise ValueError("Missing driver abbreviations found.")

    if duplicate_drivers:
        raise ValueError("Duplicate driver abbreviations found.")

    # Parse lap times into numeric seconds
    lap_times = pd.to_timedelta(
        laps["LapTime"], errors="coerce"
    ).dt.total_seconds()

    valid_lap_times = lap_times.dropna()

    invalid_nonpositive = (valid_lap_times <= 0).sum()

    # Driver coverage
    result_driver_count = results["Abbreviation"].nunique()
    lap_driver_count = laps["Driver"].nunique()

    # Qualifying stage coverage
    qualifying_stage_counts = {}

    for stage in ["Q1", "Q2", "Q3"]:
        stage_times = pd.to_timedelta(
            results[stage], errors="coerce"
        )
        qualifying_stage_counts[stage] = int(stage_times.notna().sum())

    # Tyre compound distribution
    compound_counts = (
        laps["Compound"]
        .fillna("Unknown")
        .value_counts()
        .to_dict()
    )

    # Lap time statistics
    fastest_lap_seconds = (
        float(valid_lap_times.min())
        if not valid_lap_times.empty else None
    )

    report = {
        "dataset": "2024 Bahrain Grand Prix Qualifying",
        "validation_status": (
            "PASS" if invalid_nonpositive == 0 else "REVIEW"
        ),
        "driver_results_count": int(len(results)),
        "lap_record_count": int(len(laps)),
        "unique_result_drivers": int(result_driver_count),
        "unique_lap_drivers": int(lap_driver_count),
        "duplicate_driver_abbreviations": int(duplicate_drivers),
        "duplicate_positions": int(duplicate_positions),
        "valid_lap_times": int(len(valid_lap_times)),
        "missing_lap_times": int(lap_times.isna().sum()),
        "nonpositive_lap_times": int(invalid_nonpositive),
        "fastest_recorded_lap_seconds": fastest_lap_seconds,
        "qualifying_stage_participation": qualifying_stage_counts,
        "tyre_compound_distribution": compound_counts
    }

    report_dir = ROOT / "reports" / "quality"
    report_dir.mkdir(parents=True, exist_ok=True)

    report_file = report_dir / "bahrain_2024_qualifying.json"

    with open(report_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== DATASET QUALITY REPORT ==========\n")

    for key, value in report.items():
        print(f"{key}: {value}")

    logger.info("Quality report saved: %s", report_file)
    logger.info("Dataset validation completed")


if __name__ == "__main__":
    main()

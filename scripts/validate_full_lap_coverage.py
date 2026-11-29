
import json
import pandas as pd

from src.utils.file_manager import ROOT
from src.utils.logger import setup_logger


def main():
    logger = setup_logger("lap_coverage")

    base = (
        ROOT / "data" / "processed" / "2024"
        / "01_Bahrain_Grand_Prix"
        / "Qualifying" / "telemetry"
    )

    metadata_file = base / "comparison_metadata.json"

    with open(metadata_file, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    report = {}

    for driver in ["VER", "LEC"]:
        file_path = base / f"{driver}_car_data_distance.csv"

        df = pd.read_csv(file_path)

        df["Time"] = pd.to_timedelta(df["Time"])
        df = df.sort_values("Time")

        distance = df["Distance"]
        intervals = df["Time"].diff().dt.total_seconds().dropna()

        expected_duration = metadata["drivers"][driver][
            "selected_lap_time_seconds"
        ]

        first_time = df["Time"].iloc[0].total_seconds()
        last_time = df["Time"].iloc[-1].total_seconds()

        report[driver] = {
            "samples": int(len(df)),
            "expected_lap_duration_seconds": expected_duration,
            "first_sample_time_seconds": first_time,
            "last_sample_time_seconds": last_time,
            "observed_time_span_seconds": last_time - first_time,
            "start_offset_seconds": first_time,
            "end_offset_seconds": expected_duration - last_time,
            "first_distance_m": float(distance.iloc[0]),
            "last_distance_m": float(distance.iloc[-1]),
            "distance_span_m": float(distance.iloc[-1] - distance.iloc[0]),
            "distance_monotonic": bool(
                distance.is_monotonic_increasing
            ),
            "time_monotonic": bool(
                df["Time"].is_monotonic_increasing
            ),
            "median_sample_interval_seconds": float(
                intervals.median()
            ),
            "maximum_sample_interval_seconds": float(
                intervals.max()
            )
        }

    print("\n========== FULL LAP COVERAGE REPORT ==========\n")

    for driver, values in report.items():
        print(f"\n{driver}")

        for key, value in values.items():
            print(f"{key}: {value}")

    output_file = base / "full_lap_coverage_report.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    logger.info("Coverage report saved: %s", output_file)


if __name__ == "__main__":
    main()

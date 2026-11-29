
import json

from src.utils.file_manager import ROOT
from src.utils.logger import setup_logger

from src.analysis.relative_telemetry_analysis import (
    build_relative_comparison
)


def main():
    logger = setup_logger("relative_comparison")

    telemetry_dir = (
        ROOT / "data" / "processed" / "2024"
        / "01_Bahrain_Grand_Prix"
        / "Qualifying" / "telemetry"
    )

    ver_file = telemetry_dir / "VER_car_data_distance.csv"
    lec_file = telemetry_dir / "LEC_car_data_distance.csv"

    comparison, metadata = build_relative_comparison(
        ver_file,
        lec_file
    )

    output_dir = ROOT / "reports" / "comparisons"
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_file = (
        output_dir / "bahrain_2024_ver_vs_lec_relative.csv"
    )

    json_file = (
        output_dir / "bahrain_2024_ver_vs_lec_relative.json"
    )

    comparison.to_csv(csv_file, index=False)

    with open(json_file, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n========== RELATIVE DISTANCE COMPARISON ==========\n")

    print("Comparison points:", metadata["comparison_points"])

    print(
        "VER observed distance:",
        round(metadata["ver_distance_span_m"], 2), "m"
    )

    print(
        "LEC observed distance:",
        round(metadata["lec_distance_span_m"], 2), "m"
    )

    print("\nMean channel differences (VER minus LEC):")

    for channel in ["Speed", "Throttle", "RPM"]:
        print(
            channel,
            round(comparison[f"Delta_{channel}"].mean(), 3)
        )

    print("\nCSV:", csv_file)
    print("Metadata:", json_file)

    logger.info("Relative-distance comparison completed")


if __name__ == "__main__":
    main()

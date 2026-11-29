
import json

from src.utils.file_manager import ROOT
from src.utils.logger import setup_logger

from src.analysis.telemetry_analysis import (
    build_driver_comparison,
    create_comparison_summary
)


def main():
    logger = setup_logger("driver_comparison")

    telemetry_dir = (
        ROOT / "data" / "processed" / "2024"
        / "01_Bahrain_Grand_Prix"
        / "Qualifying" / "telemetry"
    )

    ver_file = telemetry_dir / "VER_car_data_distance.csv"
    lec_file = telemetry_dir / "LEC_car_data_distance.csv"

    logger.info("Starting VER vs LEC telemetry comparison")

    comparison = build_driver_comparison(
        ver_file,
        lec_file
    )

    summary = create_comparison_summary(comparison)

    output_dir = ROOT / "reports" / "comparisons"
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_file = (
        output_dir / "bahrain_2024_ver_vs_lec.csv"
    )

    summary_file = (
        output_dir / "bahrain_2024_ver_vs_lec.json"
    )

    comparison.to_csv(comparison_file, index=False)

    with open(summary_file, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== DRIVER COMPARISON ==========\n")

    print("Comparison points:", summary["comparison_points"])

    print(
        "Common distance:",
        round(summary["common_distance_start_m"], 2),
        "to",
        round(summary["common_distance_end_m"], 2),
        "metres"
    )

    print("\n========== TELEMETRY DIFFERENCES ==========\n")

    for channel, values in summary["channels"].items():
        print(f"\n{channel} (VER minus LEC)")
        print("Mean:", round(values["mean_delta"], 3))
        print("Minimum:", round(values["minimum_delta"], 3))
        print("Maximum:", round(values["maximum_delta"], 3))

    print("\nBrake active sample counts:")
    print(summary["brake_active_points"])

    logger.info("Comparison CSV saved: %s", comparison_file)
    logger.info("Comparison summary saved: %s", summary_file)
    logger.info("Driver comparison completed successfully")


if __name__ == "__main__":
    main()

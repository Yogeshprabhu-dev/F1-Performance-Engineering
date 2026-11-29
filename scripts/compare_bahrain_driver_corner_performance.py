
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
)

CORNER_FILE = BASE / "corner_detection" / "corner_phase_metrics.csv"

THROTTLE_FILE = (
    BASE / "corner_detection"
    / "throttle_pickup_detection_v2.csv"
)

OUTPUT_DIR = BASE / "corner_detection"


def main():

    corners = pd.read_csv(CORNER_FILE)
    throttle = pd.read_csv(THROTTLE_FILE)

    merged = corners.merge(
        throttle,
        on=["Driver", "Corner", "Apex_candidate_distance_m"],
        how="left",
        validate="one_to_one"
    )

    if len(merged) != 16:
        raise ValueError(
            f"Expected 16 records, received {len(merged)}"
        )

    # Calculate meaningful throttle distance after apex.
    merged["Meaningful_throttle_distance_after_apex_m"] = (
        merged["Meaningful_throttle_distance_after_apex_m"]
    )

    # Create driver comparison table.
    comparison = merged.pivot(
        index="Corner",
        columns="Driver",
        values=[
            "Entry_speed_kmh",
            "Apex_candidate_speed_kmh",
            "Throttle_at_apex_pct",
            "Meaningful_throttle_distance_after_apex_m",
            "Full_throttle_distance_after_apex_m",
            "Speed_50m_after_apex_kmh",
            "Speed_100m_after_apex_kmh"
        ]
    )

    comparison.columns = [
        f"{metric}_{driver}"
        for metric, driver in comparison.columns
    ]

    comparison = comparison.reset_index()

    # Positive difference means VER has a higher value.
    metrics = [
        "Entry_speed_kmh",
        "Apex_candidate_speed_kmh",
        "Throttle_at_apex_pct",
        "Meaningful_throttle_distance_after_apex_m",
        "Full_throttle_distance_after_apex_m",
        "Speed_50m_after_apex_kmh",
        "Speed_100m_after_apex_kmh"
    ]

    for metric in metrics:

        ver_column = f"{metric}_VER"
        lec_column = f"{metric}_LEC"

        if ver_column in comparison and lec_column in comparison:
            comparison[f"{metric}_VER_minus_LEC"] = (
                comparison[ver_column]
                - comparison[lec_column]
            )

    output_file = (
        OUTPUT_DIR / "driver_corner_performance_comparison.csv"
    )

    comparison.to_csv(output_file, index=False)

    print("\nBAHRAIN 2024 DRIVER PERFORMANCE COMPARISON")
    print("=" * 85)

    print("Drivers: VER vs LEC")
    print("Corners/events:", len(comparison))

    print("\nMinimum-speed comparison:")

    print(
        comparison[
            [
                "Corner",
                "Apex_candidate_speed_kmh_VER",
                "Apex_candidate_speed_kmh_LEC",
                "Apex_candidate_speed_kmh_VER_minus_LEC"
            ]
        ].to_string(index=False)
    )

    print("\nSpeed recovery comparison:")

    print(
        comparison[
            [
                "Corner",
                "Speed_50m_after_apex_kmh_VER",
                "Speed_50m_after_apex_kmh_LEC",
                "Speed_100m_after_apex_kmh_VER",
                "Speed_100m_after_apex_kmh_LEC"
            ]
        ].to_string(index=False)
    )

    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()

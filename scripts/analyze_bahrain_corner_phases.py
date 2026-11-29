
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.detect_bahrain_corner_phases import load_and_resample


ROOT = Path(__file__).resolve().parents[1]

BASE = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
)

CORNERS_FILE = (
    ROOT / "data" / "external" / "circuits"
    / "bahrain_2024_corners_with_distance.csv"
)

MATCHES_FILE = (
    BASE / "corner_detection"
    / "braking_zone_corner_matches.csv"
)

OUTPUT_DIR = BASE / "corner_detection"

DRIVERS = ["VER", "LEC"]

# Acceleration onset must persist over 3 consecutive
# 5-metre samples.
ACCELERATION_THRESHOLD = 0.03
PERSISTENCE_POINTS = 3

# Search for acceleration onset up to 100m after
# the minimum-speed candidate.
ACCELERATION_SEARCH_DISTANCE_M = 100.0


def interpolate_speed(data, target_distance):
    """Interpolate smoothed speed at a requested distance."""

    distance = data["Distance_m"].to_numpy()
    speed = data["Speed_smooth_kmh"].to_numpy()

    if target_distance < distance.min():
        return np.nan

    if target_distance > distance.max():
        return np.nan

    return float(np.interp(target_distance, distance, speed))


def detect_acceleration_onset(data, apex_distance):
    """
    Find the first sustained positive speed gradient
    after the minimum-speed candidate.

    This is an estimated acceleration onset, not a
    confirmed physical throttle application point.
    """

    section = data[
        (data["Distance_m"] > apex_distance)
        & (
            data["Distance_m"]
            <= apex_distance + ACCELERATION_SEARCH_DISTANCE_M
        )
    ].copy()

    if len(section) < PERSISTENCE_POINTS:
        return None

    gradients = section[
        "Speed_gradient_kmh_per_m"
    ].to_numpy()

    distances = section["Distance_m"].to_numpy()

    for i in range(
        len(gradients) - PERSISTENCE_POINTS + 1
    ):

        candidate = gradients[
            i:i + PERSISTENCE_POINTS
        ]

        if np.all(candidate >= ACCELERATION_THRESHOLD):

            onset_distance = float(distances[i])

            return {
                "distance": onset_distance,
                "gradient": float(gradients[i])
            }

    return None


def analyze_driver_corner(driver, match, corner_distance, data):

    braking_start = float(match["Braking_start_m"])

    candidate_apex = float(
        match["Minimum_candidate_distance_m"]
    )

    # Restrict minimum-speed search to the detected
    # braking start through the existing apex candidate.
    event_section = data[
        (data["Distance_m"] >= braking_start)
        & (data["Distance_m"] <= candidate_apex)
    ].copy()

    if event_section.empty:
        raise ValueError(
            f"No telemetry between braking start and "
            f"minimum-speed candidate for {driver}, "
            f"T{int(match['Corner'])}"
        )

    apex_row = event_section.loc[
        event_section["Speed_smooth_kmh"].idxmin()
    ]

    apex_distance = float(apex_row["Distance_m"])
    minimum_speed = float(apex_row["Speed_smooth_kmh"])

    entry_speed = interpolate_speed(
        data,
        braking_start
    )

    acceleration = detect_acceleration_onset(
        data,
        apex_distance
    )

    if acceleration is not None:
        acceleration_distance = acceleration["distance"]
        acceleration_speed = interpolate_speed(
            data,
            acceleration_distance
        )
        acceleration_gradient = acceleration["gradient"]
    else:
        acceleration_distance = np.nan
        acceleration_speed = np.nan
        acceleration_gradient = np.nan

    speed_50m = interpolate_speed(
        data,
        apex_distance + 50.0
    )

    speed_100m = interpolate_speed(
        data,
        apex_distance + 100.0
    )

    # Average speed change per metre between entry and apex.
    if apex_distance > braking_start:
        average_deceleration = (
            minimum_speed - entry_speed
        ) / (apex_distance - braking_start)
    else:
        average_deceleration = np.nan

    # Maximum negative speed gradient during the
    # braking-start-to-apex interval.
    gradient_values = event_section[
        "Speed_gradient_kmh_per_m"
    ].to_numpy()

    maximum_deceleration = (
        float(np.min(gradient_values))
        if len(gradient_values)
        else np.nan
    )

    return {
        "Driver": driver,
        "Corner": int(match["Corner"]),
        "Corner_marker_distance_m": round(
            corner_distance, 2
        ),
        "Braking_onset_distance_m": round(
            braking_start, 2
        ),
        "Entry_speed_kmh": round(
            entry_speed, 2
        ),
        "Apex_candidate_distance_m": round(
            apex_distance, 2
        ),
        "Apex_candidate_speed_kmh": round(
            minimum_speed, 2
        ),
        "Apex_to_marker_distance_m": round(
            apex_distance - corner_distance, 2
        ),
        "Average_deceleration_kmh_per_m": round(
            average_deceleration, 4
        ),
        "Maximum_deceleration_kmh_per_m": round(
            maximum_deceleration, 4
        ),
        "Acceleration_onset_distance_m": (
            round(acceleration_distance, 2)
            if pd.notna(acceleration_distance)
            else np.nan
        ),
        "Acceleration_onset_speed_kmh": (
            round(acceleration_speed, 2)
            if pd.notna(acceleration_speed)
            else np.nan
        ),
        "Acceleration_onset_gradient": (
            round(acceleration_gradient, 4)
            if pd.notna(acceleration_gradient)
            else np.nan
        ),
        "Speed_50m_after_apex_kmh": (
            round(speed_50m, 2)
            if pd.notna(speed_50m)
            else np.nan
        ),
        "Speed_100m_after_apex_kmh": (
            round(speed_100m, 2)
            if pd.notna(speed_100m)
            else np.nan
        ),
        "Acceleration_onset_detected": (
            acceleration is not None
        )
    }


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    corners = pd.read_csv(CORNERS_FILE)
    matches = pd.read_csv(MATCHES_FILE)

    telemetry = {
        driver: load_and_resample(driver)
        for driver in DRIVERS
    }

    results = []

    print("\nBAHRAIN 2024 CORNER PHASE ANALYSIS")
    print("=" * 75)

    for driver in DRIVERS:

        print(f"\nProcessing {driver}...")

        driver_matches = matches[
            matches["Driver"] == driver
        ]

        for _, match in driver_matches.iterrows():

            corner_number = int(match["Corner"])

            corner_row = corners[
                corners["Number"] == corner_number
            ]

            if corner_row.empty:
                raise ValueError(
                    f"Corner marker not found: T{corner_number}"
                )

            corner_distance = float(
                corner_row.iloc[0]["Distance"]
            )

            result = analyze_driver_corner(
                driver,
                match,
                corner_distance,
                telemetry[driver]
            )

            results.append(result)

            print(
                f"T{corner_number}: "
                f"Entry {result['Entry_speed_kmh']:.2f} km/h | "
                f"Minimum {result['Apex_candidate_speed_kmh']:.2f} km/h | "
                f"Acceleration onset "
                f"{result['Acceleration_onset_distance_m']}"
            )

    output = pd.DataFrame(results)

    output = output.sort_values(
        ["Corner", "Driver"]
    ).reset_index(drop=True)

    output_file = (
        OUTPUT_DIR / "corner_phase_metrics.csv"
    )

    output.to_csv(output_file, index=False)

    print("\n" + "=" * 75)
    print("CORNER PHASE ANALYSIS COMPLETED")
    print("Records:", len(output))
    print(
        "Acceleration onsets detected:",
        int(output["Acceleration_onset_detected"].sum())
    )
    print("Saved:", output_file)

    print("\nFinal metrics:")
    print(
        output[
            [
                "Driver",
                "Corner",
                "Entry_speed_kmh",
                "Apex_candidate_speed_kmh",
                "Acceleration_onset_distance_m",
                "Speed_50m_after_apex_kmh",
                "Speed_100m_after_apex_kmh"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

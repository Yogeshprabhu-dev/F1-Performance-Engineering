
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd

from src.data_collection.fastf1_config import configure_fastf1


ROOT = Path.cwd()

TELEMETRY_DIR = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
    / "position_telemetry"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
    / "corner_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTPUT_DIR / "fastf1_corner_distance_alignment.csv"
)

COORDINATE_SCALE = 10.0


def load_circuit_corners():

    configure_fastf1()

    session = fastf1.get_session(2024, 1, "Q")

    session.load(
        telemetry=True,
        weather=False,
        messages=False
    )

    corners = session.get_circuit_info().corners.copy()

    required = ["Number", "X", "Y", "Distance"]

    missing = [
        col for col in required
        if col not in corners.columns
    ]

    if missing:
        raise ValueError(
            f"Missing circuit information columns: {missing}"
        )

    corners = corners.dropna(subset=required).copy()

    corners["X_m"] = corners["X"] / COORDINATE_SCALE
    corners["Y_m"] = corners["Y"] / COORDINATE_SCALE

    return corners.sort_values("Number").reset_index(drop=True)


def load_driver_telemetry(driver):

    path = (
        TELEMETRY_DIR
        / f"{driver}_merged_telemetry.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = ["X", "Y", "Distance", "Speed"]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{driver} telemetry missing columns: {missing}"
        )

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required).copy()

    # Preserve chronological order.
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(
            df["Date"], errors="coerce"
        )
        df = df.sort_values("Date")

    elif "Time" in df.columns:
        df["Time"] = pd.to_timedelta(
            df["Time"], errors="coerce"
        )
        df = df.sort_values("Time")

    df = df.reset_index(drop=True)

    df["X_m"] = df["X"] / COORDINATE_SCALE
    df["Y_m"] = df["Y"] / COORDINATE_SCALE

    return df


def validate_driver(corners, telemetry, driver):

    results = []

    distance_values = telemetry["Distance"].to_numpy()
    telemetry_xy = telemetry[["X_m", "Y_m"]].to_numpy()

    for _, corner in corners.iterrows():

        target_xy = np.array([
            corner["X_m"],
            corner["Y_m"]
        ])

        # Method 1: nearest coordinate sample.
        xy_distances = np.linalg.norm(
            telemetry_xy - target_xy,
            axis=1
        )

        xy_index = int(np.argmin(xy_distances))

        # Method 2: nearest FastF1 distance sample.
        marker_distance = float(corner["Distance"])

        distance_differences = np.abs(
            distance_values - marker_distance
        )

        distance_index = int(
            np.argmin(distance_differences)
        )

        xy_sample = telemetry.iloc[xy_index]
        distance_sample = telemetry.iloc[distance_index]

        xy_method_offset = (
            float(xy_sample["Distance"]) - marker_distance
        )

        distance_method_xy_error = float(
            np.linalg.norm(
                np.array([
                    distance_sample["X_m"],
                    distance_sample["Y_m"]
                ]) - target_xy
            )
        )

        results.append({
            "driver": driver,
            "corner_number": int(corner["Number"]),
            "corner_distance_m": marker_distance,

            "xy_nearest_sample_index": xy_index,
            "xy_nearest_sample_distance_m":
                float(xy_sample["Distance"]),
            "xy_nearest_coordinate_error_m":
                float(xy_distances[xy_index]),

            "distance_nearest_sample_index": distance_index,
            "distance_nearest_sample_distance_m":
                float(distance_sample["Distance"]),
            "distance_nearest_sample_error_m":
                float(distance_differences[distance_index]),
            "distance_method_coordinate_error_m":
                distance_method_xy_error,

            "sample_index_difference":
                abs(xy_index - distance_index),

            "distance_offset_at_xy_match_m":
                xy_method_offset
        })

    return pd.DataFrame(results)


def main():

    print("\nValidating FastF1 corner distance alignment...")

    corners = load_circuit_corners()

    all_results = []

    for driver in ["VER", "LEC"]:

        print(f"\nProcessing {driver}...")

        telemetry = load_driver_telemetry(driver)

        distances = telemetry["Distance"]

        print(f"Samples: {len(telemetry)}")
        print(f"Distance minimum: {distances.min():.3f} m")
        print(f"Distance maximum: {distances.max():.3f} m")
        print(
            "Distance monotonic:",
            bool(distances.is_monotonic_increasing)
        )

        result = validate_driver(
            corners,
            telemetry,
            driver
        )

        all_results.append(result)

        print("\nCoordinate matching versus distance matching:")

        print(
            result[
                [
                    "corner_number",
                    "distance_offset_at_xy_match_m",
                    "distance_nearest_sample_error_m",
                    "distance_method_coordinate_error_m",
                    "sample_index_difference"
                ]
            ].round(2).to_string(index=False)
        )

        print(
            "\nMean coordinate error using Distance matching: "
            f"{result['distance_method_coordinate_error_m'].mean():.2f} m"
        )

    output = pd.concat(
        all_results,
        ignore_index=True
    )

    output.to_csv(OUTPUT_FILE, index=False)

    print("\n========== VALIDATION SUMMARY ==========")
    print(f"Total matches: {len(output)}")
    print(f"Expected: {len(corners) * 2}")
    print(
        "Mean distance-method coordinate error: "
        f"{output['distance_method_coordinate_error_m'].mean():.2f} m"
    )
    print(
        "Maximum distance-method coordinate error: "
        f"{output['distance_method_coordinate_error_m'].max():.2f} m"
    )

    print(f"\nReport saved: {OUTPUT_FILE}")
    print("\nDistance alignment validation completed.")


if __name__ == "__main__":
    main()


from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path.cwd()

COORDINATE_SCALE = 10.0

CORNER_FILE = (
    ROOT
    / "data"
    / "external"
    / "circuits"
    / "bahrain_2024_corners.csv"
)

TELEMETRY_DIR = (
    ROOT
    / "data"
    / "processed"
    / "2024"
    / "01_Bahrain_Grand_Prix"
    / "Qualifying"
    / "position_telemetry"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "2024"
    / "01_Bahrain_Grand_Prix"
    / "Qualifying"
    / "corner_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "corner_alignment_validation.csv"


# --------------------------------------------------
# LOAD CORNERS
# --------------------------------------------------

def load_corners():

    if not CORNER_FILE.exists():
        raise FileNotFoundError(CORNER_FILE)

    corners = pd.read_csv(CORNER_FILE)

    required = ["Number", "X", "Y"]

    if not all(col in corners.columns for col in required):
        raise ValueError("Corner CSV is missing required columns.")

    corners = corners.dropna(subset=required).copy()

    corners["X"] = pd.to_numeric(corners["X"])
    corners["Y"] = pd.to_numeric(corners["Y"])

    corners["X_m"] = corners["X"] / COORDINATE_SCALE
    corners["Y_m"] = corners["Y"] / COORDINATE_SCALE

    return corners.sort_values("Number").reset_index(drop=True)


# --------------------------------------------------
# LOAD DRIVER TELEMETRY
# --------------------------------------------------

def load_driver_telemetry(driver):

    path = (
        TELEMETRY_DIR
        / f"{driver}_merged_telemetry.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = ["X", "Y", "Speed"]

    if not all(col in df.columns for col in required):
        raise ValueError(
            f"{driver} telemetry is missing required columns."
        )

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required).copy()

    # Convert FastF1 coordinates from decimetres to metres.
    df["X_m"] = df["X"] / COORDINATE_SCALE
    df["Y_m"] = df["Y"] / COORDINATE_SCALE

    return df.reset_index(drop=True)


# --------------------------------------------------
# FIND NEAREST TELEMETRY SAMPLE
# --------------------------------------------------

def match_corners(corners, telemetry, driver):

    results = []

    telemetry_xy = telemetry[
        ["X_m", "Y_m"]
    ].to_numpy(dtype=float)

    for _, corner in corners.iterrows():

        corner_xy = np.array([
            corner["X_m"],
            corner["Y_m"]
        ])

        differences = telemetry_xy - corner_xy

        distances = np.sqrt(
            np.sum(differences ** 2, axis=1)
        )

        nearest_index = int(np.argmin(distances))

        nearest = telemetry.iloc[nearest_index]

        results.append({
            "corner_number": int(corner["Number"]),
            "driver": driver,
            "corner_x_m": corner["X_m"],
            "corner_y_m": corner["Y_m"],
            "nearest_sample_index": nearest_index,
            "nearest_sample_x_m": nearest["X_m"],
            "nearest_sample_y_m": nearest["Y_m"],
            "nearest_distance_m": distances[nearest_index],
            "nearest_speed_kmh": nearest["Speed"]
        })

    return results


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nStarting Bahrain corner alignment validation...")

    corners = load_corners()

    print(f"\nLoaded circuit corners: {len(corners)}")

    all_results = []

    for driver in ["VER", "LEC"]:

        print(f"\nProcessing {driver} telemetry...")

        telemetry = load_driver_telemetry(driver)

        print(f"Telemetry samples: {len(telemetry)}")

        results = match_corners(
            corners,
            telemetry,
            driver
        )

        all_results.extend(results)

    output = pd.DataFrame(all_results)

    output.to_csv(OUTPUT_FILE, index=False)

    print("\n========== CORNER ALIGNMENT RESULTS ==========")

    for driver in ["VER", "LEC"]:

        driver_data = output[
            output["driver"] == driver
        ]

        print(f"\n{driver}")

        print(
            driver_data[
                [
                    "corner_number",
                    "nearest_distance_m",
                    "nearest_speed_kmh"
                ]
            ].to_string(index=False)
        )

        print(
            "\nMean nearest distance: "
            f"{driver_data['nearest_distance_m'].mean():.2f} m"
        )

        print(
            "Maximum nearest distance: "
            f"{driver_data['nearest_distance_m'].max():.2f} m"
        )

    print("\n========== VALIDATION SUMMARY ==========")

    print(f"Total corner matches: {len(output)}")
    print("Expected matches: 30")
    print(f"Output saved: {OUTPUT_FILE}")

    print(
        "\nNote: Nearest distance measures the distance "
        "from a circuit corner marker to the nearest "
        "recorded telemetry sample. It is not a corner "
        "detection accuracy score."
    )

    print("\nCorner alignment validation completed.")


if __name__ == "__main__":
    main()

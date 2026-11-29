
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path.cwd()

SCALE = 10.0

CORNER_FILE = (
    ROOT / "data" / "external" / "circuits"
    / "bahrain_2024_corners.csv"
)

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

SUMMARY_FILE = OUTPUT_DIR / "corner_speed_summary.csv"
PROFILES_FILE = OUTPUT_DIR / "corner_speed_profiles.csv"

WINDOW_METRES = 120.0
REFERENCE_METRES = 100.0


# --------------------------------------------------
# LOAD CORNER DATA
# --------------------------------------------------

def load_corners():

    corners = pd.read_csv(CORNER_FILE)

    required = ["Number", "X", "Y"]

    if not all(column in corners.columns for column in required):
        raise ValueError("Corner file is missing required columns.")

    corners = corners.dropna(subset=required).copy()

    corners["X_m"] = corners["X"] / SCALE
    corners["Y_m"] = corners["Y"] / SCALE

    return corners.sort_values("Number").reset_index(drop=True)


# --------------------------------------------------
# LOAD TELEMETRY
# --------------------------------------------------

def load_telemetry(driver):

    path = TELEMETRY_DIR / f"{driver}_merged_telemetry.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = ["X", "Y", "Speed"]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{driver}: missing telemetry columns: {missing}"
        )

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

    df = df.copy()

    for column in ["X", "Y", "Speed", "Throttle", "Brake"]:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

    df = df.dropna(
        subset=["X", "Y", "Speed"]
    ).reset_index(drop=True)

    # Convert coordinates into metres.
    df["X_m"] = df["X"] / SCALE
    df["Y_m"] = df["Y"] / SCALE

    # Calculate cumulative travelled distance from
    # consecutive recorded XY positions.
    dx = df["X_m"].diff().fillna(0)
    dy = df["Y_m"].diff().fillna(0)

    df["StepDistance_m"] = np.sqrt(
        dx ** 2 + dy ** 2
    )

    df["PathDistance_m"] = (
        df["StepDistance_m"].cumsum()
    )

    return df


# --------------------------------------------------
# GET VALUE AT REFERENCE DISTANCE
# --------------------------------------------------

def get_nearest_value(window, target_distance, column):

    if column not in window.columns:
        return np.nan

    valid = window.dropna(subset=[column])

    if valid.empty:
        return np.nan

    index = (
        valid["RelativeDistance_m"] - target_distance
    ).abs().idxmin()

    return valid.loc[index, column]


# --------------------------------------------------
# ANALYZE ONE CORNER
# --------------------------------------------------

def analyze_corner(corner, telemetry, driver):

    corner_x = corner["X_m"]
    corner_y = corner["Y_m"]

    # Find telemetry sample closest to corner marker.
    distances = np.sqrt(
        (telemetry["X_m"] - corner_x) ** 2
        + (telemetry["Y_m"] - corner_y) ** 2
    )

    nearest_index = int(distances.idxmin())

    nearest_distance = float(distances.loc[nearest_index])

    center_path_distance = telemetry.loc[
        nearest_index, "PathDistance_m"
    ]

    data = telemetry.copy()

    data["RelativeDistance_m"] = (
        data["PathDistance_m"] - center_path_distance
    )

    # Select the local corner window.
    window = data[
        data["RelativeDistance_m"].between(
            -WINDOW_METRES,
            WINDOW_METRES
        )
    ].copy()

    if window.empty:
        raise ValueError(
            f"No telemetry window for {driver}, "
            f"corner {corner['Number']}"
        )

    # Minimum speed within the window.
    minimum_index = window["Speed"].idxmin()
    minimum_sample = window.loc[minimum_index]

    # Reference speeds at -100m and +100m.
    entry_speed = get_nearest_value(
        window, -REFERENCE_METRES, "Speed"
    )

    exit_speed = get_nearest_value(
        window, REFERENCE_METRES, "Speed"
    )

    # Brake and throttle values at minimum speed.
    minimum_throttle = (
        minimum_sample["Throttle"]
        if "Throttle" in window.columns
        else np.nan
    )

    minimum_brake = (
        minimum_sample["Brake"]
        if "Brake" in window.columns
        else np.nan
    )

    if "Brake" in window.columns:
        brake_active_samples = int(
            (window["Brake"].fillna(0) > 0).sum()
        )
    else:
        brake_active_samples = np.nan

    summary = {
        "corner_number": int(corner["Number"]),
        "driver": driver,
        "marker_nearest_distance_m": nearest_distance,
        "entry_speed_at_minus_100m_kmh": entry_speed,
        "minimum_speed_kmh": minimum_sample["Speed"],
        "minimum_speed_relative_distance_m":
            minimum_sample["RelativeDistance_m"],
        "exit_speed_at_plus_100m_kmh": exit_speed,
        "throttle_at_minimum_speed": minimum_throttle,
        "brake_at_minimum_speed": minimum_brake,
        "brake_active_samples": brake_active_samples,
        "window_samples": len(window)
    }

    # Retain the local profile for plotting and review.
    profile = window[
        [
            column for column in
            [
                "RelativeDistance_m",
                "Speed",
                "Throttle",
                "Brake",
                "nGear"
            ]
            if column in window.columns
        ]
    ].copy()

    profile.insert(0, "driver", driver)
    profile.insert(0, "corner_number", int(corner["Number"]))

    return summary, profile


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nStarting Bahrain corner speed analysis...")

    corners = load_corners()

    all_summaries = []
    all_profiles = []

    for driver in ["VER", "LEC"]:

        print(f"\nAnalyzing {driver}...")

        telemetry = load_telemetry(driver)

        print(f"Telemetry samples: {len(telemetry)}")

        for _, corner in corners.iterrows():

            summary, profile = analyze_corner(
                corner,
                telemetry,
                driver
            )

            all_summaries.append(summary)
            all_profiles.append(profile)

    summary_df = pd.DataFrame(all_summaries)

    profile_df = pd.concat(
        all_profiles,
        ignore_index=True
    )

    summary_df.to_csv(SUMMARY_FILE, index=False)
    profile_df.to_csv(PROFILES_FILE, index=False)

    print("\n========== CORNER SPEED SUMMARY ==========")

    for driver in ["VER", "LEC"]:

        print(f"\n{driver}")

        driver_results = summary_df[
            summary_df["driver"] == driver
        ]

        print(
            driver_results[
                [
                    "corner_number",
                    "entry_speed_at_minus_100m_kmh",
                    "minimum_speed_kmh",
                    "minimum_speed_relative_distance_m",
                    "exit_speed_at_plus_100m_kmh"
                ]
            ].round(2).to_string(index=False)
        )

    print("\n========== OUTPUT ==========")

    print(f"Total corner summaries: {len(summary_df)}")
    print(f"Expected: {len(corners) * 2}")
    print(f"Summary: {SUMMARY_FILE}")
    print(f"Profiles: {PROFILES_FILE}")

    print("\nCorner speed analysis completed successfully.")


if __name__ == "__main__":
    main()

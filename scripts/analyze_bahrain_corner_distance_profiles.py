
from pathlib import Path

import numpy as np
import pandas as pd
import fastf1

from src.data_collection.fastf1_config import configure_fastf1


ROOT = Path.cwd()

YEAR = 2024
ROUND = 1
SESSION_NAME = "Q"

DRIVERS = ["VER", "LEC"]
MAX_WINDOW_METRES = 100.0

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

SUMMARY_FILE = OUTPUT_DIR / "fastf1_corner_speed_summary.csv"
PROFILE_FILE = OUTPUT_DIR / "fastf1_corner_speed_profiles.csv"
MARKER_FILE = OUTPUT_DIR / "fastf1_corner_markers.csv"


# --------------------------------------------------
# LOAD FASTF1 CORNER DISTANCES
# --------------------------------------------------

def load_circuit_corners():

    configure_fastf1()

    session = fastf1.get_session(
        YEAR,
        ROUND,
        SESSION_NAME
    )

    session.load(
        telemetry=True,
        weather=False,
        messages=False
    )

    corners = session.get_circuit_info().corners.copy()

    required = ["Number", "Distance"]

    missing = [
        col for col in required
        if col not in corners.columns
    ]

    if missing:
        raise ValueError(
            f"Missing circuit corner columns: {missing}"
        )

    corners = corners.dropna(
        subset=required
    ).copy()

    corners["Number"] = corners["Number"].astype(int)

    corners["Distance"] = pd.to_numeric(
        corners["Distance"],
        errors="coerce"
    )

    corners = corners.dropna(
        subset=["Distance"]
    )

    corners = corners.sort_values(
        "Distance"
    ).reset_index(drop=True)

    return corners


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

    required = ["Distance", "Speed"]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{driver} missing columns: {missing}"
        )

    for col in [
        "Distance",
        "Speed",
        "Throttle",
        "Brake",
        "nGear"
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    df = df.dropna(
        subset=["Distance", "Speed"]
    ).copy()

    # Preserve chronological order.
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce"
        )
        df = df.sort_values("Date")

    elif "Time" in df.columns:
        df["Time"] = pd.to_timedelta(
            df["Time"],
            errors="coerce"
        )
        df = df.sort_values("Time")

    df = df.reset_index(drop=True)

    if not df["Distance"].is_monotonic_increasing:
        raise ValueError(
            f"{driver} Distance is not monotonic."
        )

    return df


# --------------------------------------------------
# CALCULATE NON-OVERLAPPING WINDOWS
# --------------------------------------------------

def calculate_corner_limits(corners, lap_length):

    distances = corners["Distance"].to_numpy(
        dtype=float
    )

    limits = []

    for i, marker_distance in enumerate(distances):

        previous_distance = distances[i - 1]

        next_distance = distances[
            (i + 1) % len(distances)
        ]

        previous_gap = (
            marker_distance - previous_distance
        ) % lap_length

        next_gap = (
            next_distance - marker_distance
        ) % lap_length

        left_limit = min(
            previous_gap / 2,
            MAX_WINDOW_METRES
        )

        right_limit = min(
            next_gap / 2,
            MAX_WINDOW_METRES
        )

        limits.append({
            "corner_number": int(
                corners.iloc[i]["Number"]
            ),
            "corner_distance_m": marker_distance,
            "left_limit_m": left_limit,
            "right_limit_m": right_limit
        })

    return limits


# --------------------------------------------------
# ANALYZE CORNER
# --------------------------------------------------

def analyze_corner(
    telemetry,
    corner,
    lap_length,
    driver
):

    marker = corner["corner_distance_m"]

    # Circular distance handles lap boundaries correctly.
    relative_distance = (
        (
            telemetry["Distance"].to_numpy()
            - marker
            + lap_length / 2
        ) % lap_length
    ) - lap_length / 2

    data = telemetry.copy()

    data["RelativeDistance_m"] = relative_distance

    region = data[
        (data["RelativeDistance_m"] >= -corner["left_limit_m"])
        & (data["RelativeDistance_m"] < corner["right_limit_m"])
    ].copy()

    if region.empty:
        raise ValueError(
            f"No samples in {driver} corner "
            f"{corner['corner_number']}"
        )

    region = region.sort_values(
        "RelativeDistance_m"
    )

    minimum_index = region["Speed"].idxmin()
    minimum = region.loc[minimum_index]

    marker_index = (
        region["RelativeDistance_m"].abs().idxmin()
    )

    marker_sample = region.loc[marker_index]

    start_sample = region.iloc[0]
    end_sample = region.iloc[-1]

    brake_samples = np.nan

    if "Brake" in region.columns:
        brake_samples = int(
            (region["Brake"].fillna(0) > 0).sum()
        )

    summary = {
        "driver": driver,
        "corner_number": corner["corner_number"],
        "corner_distance_m": marker,
        "region_start_m": -corner["left_limit_m"],
        "region_end_m": corner["right_limit_m"],
        "region_length_m": (
            corner["left_limit_m"]
            + corner["right_limit_m"]
        ),
        "sample_count": len(region),
        "marker_speed_kmh": marker_sample["Speed"],
        "minimum_speed_kmh": minimum["Speed"],
        "minimum_speed_relative_m":
            minimum["RelativeDistance_m"],
        "region_start_speed_kmh": start_sample["Speed"],
        "region_end_speed_kmh": end_sample["Speed"],
        "throttle_at_minimum":
            minimum.get("Throttle", np.nan),
        "brake_at_minimum":
            minimum.get("Brake", np.nan),
        "brake_active_samples": brake_samples
    }

    profile_columns = [
        col for col in [
            "Distance",
            "RelativeDistance_m",
            "Speed",
            "Throttle",
            "Brake",
            "nGear"
        ]
        if col in region.columns
    ]

    profile = region[profile_columns].copy()

    profile.insert(0, "driver", driver)
    profile.insert(
        1,
        "corner_number",
        corner["corner_number"]
    )

    return summary, profile


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nStarting FastF1 distance-based corner analysis...")

    corners = load_circuit_corners()

    corners.to_csv(
        MARKER_FILE,
        index=False
    )

    all_summaries = []
    all_profiles = []

    for driver in DRIVERS:

        print(f"\nProcessing {driver}...")

        telemetry = load_driver_telemetry(driver)

        lap_length = float(
            telemetry["Distance"].max()
        )

        print(f"Telemetry samples: {len(telemetry)}")
        print(f"Lap distance maximum: {lap_length:.2f} m")

        limits = calculate_corner_limits(
            corners,
            lap_length
        )

        driver_summary = []

        for corner in limits:

            summary, profile = analyze_corner(
                telemetry,
                corner,
                lap_length,
                driver
            )

            all_summaries.append(summary)
            all_profiles.append(profile)
            driver_summary.append(summary)

        result = pd.DataFrame(driver_summary)

        print("\nCorner results:")

        print(
            result[
                [
                    "corner_number",
                    "region_length_m",
                    "sample_count",
                    "marker_speed_kmh",
                    "minimum_speed_kmh",
                    "minimum_speed_relative_m"
                ]
            ].round(2).to_string(index=False)
        )

    summary_df = pd.DataFrame(all_summaries)

    profiles_df = pd.concat(
        all_profiles,
        ignore_index=True
    )

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False
    )

    profiles_df.to_csv(
        PROFILE_FILE,
        index=False
    )

    print("\n========== FINAL SUMMARY ==========")

    print(f"Corner markers: {len(corners)}")
    print(f"Driver count: {len(DRIVERS)}")
    print(f"Total corner results: {len(summary_df)}")
    print(f"Expected results: {len(corners) * len(DRIVERS)}")

    print(f"\nMarker file: {MARKER_FILE}")
    print(f"Summary file: {SUMMARY_FILE}")
    print(f"Profiles file: {PROFILE_FILE}")

    print("\nFastF1 distance-based analysis completed.")


if __name__ == "__main__":
    main()

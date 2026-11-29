
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()
SCALE = 10.0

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

SUMMARY_FILE = OUTPUT_DIR / "corner_region_summary.csv"
PROFILE_FILE = OUTPUT_DIR / "corner_region_profiles.csv"


def load_telemetry(driver):

    path = TELEMETRY_DIR / f"{driver}_merged_telemetry.csv"
    df = pd.read_csv(path)

    for col in ["X", "Y", "Speed", "Throttle", "Brake"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["X", "Y", "Speed"]
    ).copy()

    # Keep chronological order.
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

    # Convert decimetres to metres.
    df["X_m"] = df["X"] / SCALE
    df["Y_m"] = df["Y"] / SCALE

    dx = df["X_m"].diff().fillna(0)
    dy = df["Y_m"].diff().fillna(0)

    df["PathStep_m"] = np.hypot(dx, dy)
    df["PathDistance_m"] = df["PathStep_m"].cumsum()

    return df


def load_corner_markers(driver):

    path = OUTPUT_DIR / "corner_sequence_validation.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Run validate_bahrain_corner_sequence first: {path}"
        )

    markers = pd.read_csv(path)

    markers = markers[
        markers["driver"] == driver
    ].copy()

    markers = markers.sort_values(
        "path_distance_m"
    ).reset_index(drop=True)

    return markers


def signed_circular_distance(distance, marker, lap_length):

    return (
        (distance - marker + lap_length / 2)
        % lap_length
    ) - lap_length / 2


def analyze_driver(driver):

    telemetry = load_telemetry(driver)
    markers = load_corner_markers(driver)

    lap_length = float(
        telemetry["PathDistance_m"].iloc[-1]
    )

    marker_distances = markers[
        "path_distance_m"
    ].to_numpy(dtype=float)

    summaries = []
    profiles = []

    for i, marker in markers.iterrows():

        current_distance = float(
            marker["path_distance_m"]
        )

        previous_distance = float(
            marker_distances[i - 1]
        )

        next_distance = float(
            marker_distances[(i + 1) % len(markers)]
        )

        previous_gap = (
            current_distance - previous_distance
        ) % lap_length

        next_gap = (
            next_distance - current_distance
        ) % lap_length

        left_limit = previous_gap / 2
        right_limit = next_gap / 2

        data = telemetry.copy()

        data["RelativeDistance_m"] = (
            signed_circular_distance(
                data["PathDistance_m"].to_numpy(),
                current_distance,
                lap_length
            )
        )

        region = data[
            (data["RelativeDistance_m"] >= -left_limit)
            & (data["RelativeDistance_m"] < right_limit)
        ].copy()

        if region.empty:
            continue

        minimum_index = region["Speed"].idxmin()
        minimum = region.loc[minimum_index]

        # Sample nearest to the corner marker.
        marker_index = (
            region["RelativeDistance_m"].abs().idxmin()
        )
        marker_sample = region.loc[marker_index]

        # Speed at the region boundaries.
        start_index = (
            region["RelativeDistance_m"] + left_limit
        ).abs().idxmin()

        end_index = (
            region["RelativeDistance_m"] - right_limit
        ).abs().idxmin()

        start_sample = region.loc[start_index]
        end_sample = region.loc[end_index]

        brake_samples = np.nan

        if "Brake" in region.columns:
            brake_samples = int(
                (region["Brake"].fillna(0) > 0).sum()
            )

        summaries.append({
            "driver": driver,
            "corner_number": int(marker["corner_number"]),
            "region_start_relative_m": -left_limit,
            "region_end_relative_m": right_limit,
            "region_length_m": left_limit + right_limit,
            "sample_count": len(region),
            "marker_speed_kmh": marker_sample["Speed"],
            "minimum_speed_kmh": minimum["Speed"],
            "minimum_speed_relative_m":
                minimum["RelativeDistance_m"],
            "region_start_speed_kmh": start_sample["Speed"],
            "region_end_speed_kmh": end_sample["Speed"],
            "brake_active_samples": brake_samples
        })

        selected_columns = [
            col for col in [
                "RelativeDistance_m",
                "Speed",
                "Throttle",
                "Brake",
                "nGear"
            ]
            if col in region.columns
        ]

        profile = region[selected_columns].copy()
        profile.insert(0, "driver", driver)
        profile.insert(
            1,
            "corner_number",
            int(marker["corner_number"])
        )

        profiles.append(profile)

    return summaries, profiles, lap_length


def main():

    print("\nStarting non-overlapping corner region analysis...")

    all_summaries = []
    all_profiles = []

    for driver in ["VER", "LEC"]:

        print(f"\nProcessing {driver}...")

        summaries, profiles, lap_length = analyze_driver(driver)

        all_summaries.extend(summaries)
        all_profiles.extend(profiles)

        print(f"Reconstructed lap length: {lap_length:.2f} m")
        print(f"Corner regions generated: {len(summaries)}")

    summary_df = pd.DataFrame(all_summaries)
    profile_df = pd.concat(
        all_profiles,
        ignore_index=True
    )

    summary_df.to_csv(SUMMARY_FILE, index=False)
    profile_df.to_csv(PROFILE_FILE, index=False)

    print("\n========== CORNER REGION SUMMARY ==========")

    for driver in ["VER", "LEC"]:

        data = summary_df[
            summary_df["driver"] == driver
        ]

        print(f"\n{driver}")

        print(
            data[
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

    print("\n========== OUTPUT ==========")
    print(f"Total regions: {len(summary_df)}")
    print(f"Expected: 30")
    print(f"Summary: {SUMMARY_FILE}")
    print(f"Profiles: {PROFILE_FILE}")

    print("\nCorner region analysis completed.")


if __name__ == "__main__":
    main()


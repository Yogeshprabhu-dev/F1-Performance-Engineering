
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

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
    / "corner_detection"
)

DRIVERS = ["VER", "LEC"]

# Initial detection parameters. These will be validated and tuned.
RESAMPLE_STEP_M = 5.0
SMOOTHING_WINDOW = 5
DECELERATION_THRESHOLD = -0.12  # km/h per metre
MIN_ZONE_LENGTH_M = 15.0
MIN_SPEED_DROP_KMH = 3.0
MAX_GAP_POINTS = 2
APEX_SEARCH_AFTER_ZONE_M = 60.0


def load_and_resample(driver):
    """Load telemetry and resample speed onto a regular distance grid."""

    file_path = TELEMETRY_DIR / f"{driver}_merged_telemetry.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Telemetry file not found: {file_path}")

    df = pd.read_csv(file_path)

    required = ["Distance", "Speed", "Brake"]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"{driver}: Missing columns: {missing}")

    df = df[required].copy()

    df["Distance"] = pd.to_numeric(df["Distance"], errors="coerce")
    df["Speed"] = pd.to_numeric(df["Speed"], errors="coerce")

    df = df.dropna(subset=["Distance", "Speed"])
    df = df.sort_values("Distance")
    df = df.drop_duplicates(subset="Distance")

    if len(df) < 20:
        raise ValueError(f"{driver}: Not enough telemetry samples.")

    distance = df["Distance"].to_numpy()
    speed = df["Speed"].to_numpy()

    # Build a regular distance grid.
    grid = np.arange(
        distance.min(),
        distance.max(),
        RESAMPLE_STEP_M
    )

    # Interpolate speed onto the regular grid.
    resampled_speed = np.interp(
        grid,
        distance,
        speed
    )

    # Map the original boolean brake signal to the nearest sample.
    brake_values = df["Brake"].astype(str).str.lower().isin(
        ["true", "1", "yes"]
    ).astype(int).to_numpy()

    nearest_indices = np.searchsorted(distance, grid)
    nearest_indices = np.clip(
        nearest_indices,
        0,
        len(distance) - 1
    )

    previous_indices = np.maximum(nearest_indices - 1, 0)

    next_distance = np.abs(distance[nearest_indices] - grid)
    previous_distance = np.abs(distance[previous_indices] - grid)

    use_previous = previous_distance < next_distance

    nearest_indices[use_previous] = previous_indices[use_previous]

    resampled_brake = brake_values[nearest_indices].astype(bool)

    # Smooth speed to reduce local telemetry noise.
    smoothed_speed = (
        pd.Series(resampled_speed)
        .rolling(
            window=SMOOTHING_WINDOW,
            center=True,
            min_periods=1
        )
        .median()
        .to_numpy()
    )

    # Calculate speed gradient against distance.
    speed_gradient = np.gradient(
        smoothed_speed,
        grid
    )

    return pd.DataFrame({
        "Distance_m": grid,
        "Speed_raw_kmh": resampled_speed,
        "Speed_smooth_kmh": smoothed_speed,
        "Speed_gradient_kmh_per_m": speed_gradient,
        "Brake": resampled_brake
    })


def find_candidate_zones(data, driver):
    """Find and merge braking-related intervals."""

    gradient = data["Speed_gradient_kmh_per_m"].to_numpy()
    brake = data["Brake"].to_numpy()

    # A candidate interval is triggered by braking input
    # or sufficiently strong negative speed gradient.
    active = (
        (gradient <= DECELERATION_THRESHOLD)
        | brake
    )

    active_indices = np.flatnonzero(active)

    if len(active_indices) == 0:
        return []

    # Merge nearby active intervals.
    groups = []

    current_group = [active_indices[0]]

    for index in active_indices[1:]:

        gap = index - current_group[-1] - 1

        if gap <= MAX_GAP_POINTS:
            current_group.append(index)
        else:
            groups.append(current_group)
            current_group = [index]

    groups.append(current_group)

    distance = data["Distance_m"].to_numpy()
    speed = data["Speed_smooth_kmh"].to_numpy()

    zones = []

    for group in groups:

        start_index = group[0]
        end_index = group[-1]

        start_distance = distance[start_index]
        end_distance = distance[end_index]

        zone_length = end_distance - start_distance

        if zone_length < MIN_ZONE_LENGTH_M:
            continue

        # Search for a minimum-speed candidate from the
        # braking-zone start to at most 60m after its end.
        search_end_distance = min(
            end_distance + APEX_SEARCH_AFTER_ZONE_M,
            distance[-1]
        )

        search_indices = np.where(
            (distance >= start_distance)
            & (distance <= search_end_distance)
        )[0]

        if len(search_indices) == 0:
            continue

        minimum_index = search_indices[
            np.argmin(speed[search_indices])
        ]

        minimum_speed = speed[minimum_index]
        entry_speed = speed[start_index]

        speed_drop = entry_speed - minimum_speed

        # Remove weak fluctuations that do not represent
        # a meaningful speed reduction.
        if speed_drop < MIN_SPEED_DROP_KMH:
            continue

        zones.append({
            "Driver": driver,
            "Braking_start_m": round(start_distance, 2),
            "Braking_end_m": round(end_distance, 2),
            "Braking_zone_length_m": round(zone_length, 2),
            "Entry_speed_kmh": round(entry_speed, 2),
            "Minimum_speed_candidate_kmh": round(
                minimum_speed, 2
            ),
            "Minimum_speed_candidate_distance_m": round(
                distance[minimum_index], 2
            ),
            "Speed_drop_kmh": round(speed_drop, 2),
            "Maximum_deceleration_kmh_per_m": round(
                np.min(gradient[start_index:end_index + 1]), 4
            ),
            "Brake_signal_detected": bool(
                np.any(brake[start_index:end_index + 1])
            )
        })

    return zones


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nBahrain 2024: Braking Zone Detection")
    print("=" * 65)

    all_zones = []

    for driver in DRIVERS:

        print(f"\nProcessing driver: {driver}")

        data = load_and_resample(driver)

        print(f"Resampled points: {len(data)}")
        print(
            "Distance range:",
            round(data["Distance_m"].min(), 2),
            "to",
            round(data["Distance_m"].max(), 2),
            "metres"
        )

        print(
            "Brake-active points:",
            int(data["Brake"].sum())
        )

        zones = find_candidate_zones(data, driver)

        driver_output = pd.DataFrame(zones)

        output_file = OUTPUT_DIR / f"{driver}_braking_zones.csv"

        driver_output.to_csv(output_file, index=False)

        print(f"Candidate braking zones: {len(zones)}")
        print(f"Saved: {output_file}")

        if zones:
            print("\nDetected candidates:")
            print(
                driver_output[
                    [
                        "Braking_start_m",
                        "Braking_end_m",
                        "Entry_speed_kmh",
                        "Minimum_speed_candidate_kmh",
                        "Minimum_speed_candidate_distance_m"
                    ]
                ].to_string(index=False)
            )

        all_zones.extend(zones)

    # Save a combined result.
    combined = pd.DataFrame(all_zones)

    combined_file = OUTPUT_DIR / "combined_braking_zones.csv"

    combined.to_csv(combined_file, index=False)

    print("\n" + "=" * 65)
    print("DETECTION COMPLETED")
    print("Total candidate zones:", len(combined))
    print("Combined output:", combined_file)
    print("=" * 65)


if __name__ == "__main__":
    main()


from pathlib import Path

import numpy as np
import pandas as pd

from scripts.detect_bahrain_corner_phases import (
    load_and_resample
)


ROOT = Path(__file__).resolve().parents[1]

BASE = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
)

TELEMETRY_DIR = BASE / "position_telemetry"

METRICS_FILE = (
    BASE / "corner_detection"
    / "corner_phase_metrics.csv"
)

OUTPUT_DIR = BASE / "corner_detection"

DRIVERS = ["VER", "LEC"]

RESAMPLE_STEP_M = 5.0
SMOOTHING_WINDOW = 3

# Initial experimental threshold:
# throttle increase of at least 0.5 percentage points per metre.
THROTTLE_RISE_THRESHOLD = 0.5

# Require three consecutive qualifying samples.
PERSISTENCE_POINTS = 3

# Examine throttle from braking onset to 50m after
# the minimum-speed candidate.
POST_APEX_SEARCH_M = 50.0

# Used to distinguish an already-open throttle from
# a genuine pickup event.
ALREADY_ON_THROTTLE_THRESHOLD = 20.0


def load_throttle(driver):
    """Load throttle and interpolate onto a 5m distance grid."""

    path = (
        TELEMETRY_DIR
        / f"{driver}_merged_telemetry.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = ["Distance", "Throttle"]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{driver}: Missing columns {missing}"
        )

    df = df[required].copy()

    df["Distance"] = pd.to_numeric(
        df["Distance"], errors="coerce"
    )

    df["Throttle"] = pd.to_numeric(
        df["Throttle"], errors="coerce"
    )

    df = (
        df.dropna()
        .sort_values("Distance")
        .drop_duplicates(subset="Distance")
    )

    distance = df["Distance"].to_numpy()
    throttle = df["Throttle"].to_numpy()

    grid = np.arange(
        distance.min(),
        distance.max(),
        RESAMPLE_STEP_M
    )

    interpolated = np.interp(
        grid,
        distance,
        throttle
    )

    smoothed = (
        pd.Series(interpolated)
        .rolling(
            window=SMOOTHING_WINDOW,
            center=True,
            min_periods=1
        )
        .median()
        .to_numpy()
    )

    gradient = np.gradient(
        smoothed,
        grid
    )

    return pd.DataFrame({
        "Distance_m": grid,
        "Throttle_raw_pct": interpolated,
        "Throttle_smooth_pct": smoothed,
        "Throttle_gradient_pct_per_m": gradient
    })


def find_throttle_pickup(
    throttle_data,
    braking_start,
    apex_distance
):
    """
    Detect sustained throttle increase after the
    minimum-throttle point in the corner event window.
    """

    search_end = (
        apex_distance + POST_APEX_SEARCH_M
    )

    section = throttle_data[
        (throttle_data["Distance_m"] >= braking_start)
        & (throttle_data["Distance_m"] <= search_end)
    ].copy()

    if len(section) < PERSISTENCE_POINTS:
        return {
            "status": "INSUFFICIENT_DATA"
        }

    throttle = section[
        "Throttle_smooth_pct"
    ].to_numpy()

    distance = section[
        "Distance_m"
    ].to_numpy()

    gradient = section[
        "Throttle_gradient_pct_per_m"
    ].to_numpy()

    # Find the lowest throttle point in the search window.
    minimum_index = int(np.argmin(throttle))

    minimum_throttle = float(
        throttle[minimum_index]
    )

    minimum_distance = float(
        distance[minimum_index]
    )

    # Look for sustained positive throttle gradient
    # after the minimum throttle point.
    for i in range(
        minimum_index,
        len(gradient) - PERSISTENCE_POINTS + 1
    ):

        candidate = gradient[
            i:i + PERSISTENCE_POINTS
        ]

        if np.all(
            candidate >= THROTTLE_RISE_THRESHOLD
        ):

            pickup_distance = float(distance[i])

            return {
                "status": "DETECTED",
                "throttle_minimum_distance_m": minimum_distance,
                "throttle_minimum_pct": minimum_throttle,
                "pickup_distance_m": pickup_distance,
                "pickup_throttle_pct": float(throttle[i]),
                "pickup_gradient_pct_per_m": float(gradient[i])
            }

    # If the throttle is already high near the apex,
    # don't invent a pickup point.
    apex_index = int(
        np.argmin(np.abs(distance - apex_distance))
    )

    throttle_at_apex = float(
        throttle[apex_index]
    )

    if throttle_at_apex >= ALREADY_ON_THROTTLE_THRESHOLD:
        status = "ALREADY_ON_THROTTLE"
    else:
        status = "NO_SUSTAINED_PICKUP_DETECTED"

    return {
        "status": status,
        "throttle_minimum_distance_m": minimum_distance,
        "throttle_minimum_pct": minimum_throttle,
        "pickup_distance_m": np.nan,
        "pickup_throttle_pct": np.nan,
        "pickup_gradient_pct_per_m": np.nan
    }


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics = pd.read_csv(METRICS_FILE)

    telemetry = {
        driver: load_throttle(driver)
        for driver in DRIVERS
    }

    results = []

    print("\nBAHRAIN 2024 THROTTLE PICKUP DETECTION")
    print("=" * 85)

    for driver in DRIVERS:

        print(f"\nProcessing {driver}...")

        driver_metrics = metrics[
            metrics["Driver"] == driver
        ]

        for _, row in driver_metrics.iterrows():

            result = find_throttle_pickup(
                telemetry[driver],
                float(row["Braking_onset_distance_m"]),
                float(row["Apex_candidate_distance_m"])
            )

            record = {
                "Driver": driver,
                "Corner": int(row["Corner"]),
                "Braking_onset_distance_m": float(
                    row["Braking_onset_distance_m"]
                ),
                "Apex_candidate_distance_m": float(
                    row["Apex_candidate_distance_m"]
                ),
                "Speed_recovery_onset_distance_m": float(
                    row["Acceleration_onset_distance_m"]
                ),
                **result
            }

            if result.get("status") == "DETECTED":

                record["Pickup_to_speed_recovery_m"] = round(
                    result["pickup_distance_m"]
                    - record["Speed_recovery_onset_distance_m"],
                    2
                )

            else:
                record["Pickup_to_speed_recovery_m"] = np.nan

            results.append(record)

            print(
                f"T{record['Corner']}: "
                f"{result['status']} | "
                f"Pickup: {result.get('pickup_distance_m', np.nan)}"
            )

    output = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / "throttle_pickup_detection.csv"
    )

    output.to_csv(
        output_file,
        index=False
    )

    print("\n" + "=" * 85)
    print("THROTTLE PICKUP DETECTION COMPLETED")

    print("\nStatus summary:")
    print(
        output["status"]
        .value_counts()
        .to_string()
    )

    print("\nTotal records:", len(output))
    print("Saved:", output_file)

    print("\nDetailed results:")

    print(
        output[
            [
                "Driver",
                "Corner",
                "status",
                "throttle_minimum_pct",
                "pickup_distance_m",
                "pickup_throttle_pct",
                "Speed_recovery_onset_distance_m",
                "Pickup_to_speed_recovery_m"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

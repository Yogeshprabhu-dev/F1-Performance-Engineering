
from pathlib import Path

import numpy as np
import pandas as pd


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

# Resampling and smoothing
RESAMPLE_STEP_M = 5.0
SMOOTHING_WINDOW = 3

# Throttle thresholds
THROTTLE_THRESHOLDS = {
    "Initial_throttle": 5.0,
    "Meaningful_throttle": 20.0,
    "Full_throttle": 95.0,
}

# Three consecutive samples = 15 metres of persistence
PERSISTENCE_POINTS = 3

# Search after the minimum-speed candidate
SEARCH_DISTANCE_M = 100.0


def load_throttle(driver):
    """Load throttle telemetry and resample by distance."""

    path = TELEMETRY_DIR / f"{driver}_merged_telemetry.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = ["Distance", "Throttle"]

    missing = [
        col for col in required
        if col not in df.columns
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

    return pd.DataFrame({
        "Distance_m": grid,
        "Throttle_raw_pct": interpolated,
        "Throttle_smooth_pct": smoothed
    })


def detect_threshold_crossing(
    data,
    apex_distance,
    threshold
):
    """
    Find a sustained throttle threshold crossing
    after the minimum-speed candidate.
    """

    apex_index = int(
        np.argmin(
            np.abs(
                data["Distance_m"].to_numpy()
                - apex_distance
            )
        )
    )

    apex_throttle = float(
        data.iloc[apex_index]["Throttle_smooth_pct"]
    )

    if apex_throttle >= threshold:
        return {
            "status": "ALREADY_AT_THRESHOLD",
            "distance_m": np.nan,
            "throttle_pct": apex_throttle
        }

    search_end = apex_distance + SEARCH_DISTANCE_M

    section = data[
        (data["Distance_m"] >= apex_distance)
        & (data["Distance_m"] <= search_end)
    ].copy()

    if len(section) < PERSISTENCE_POINTS:
        return {
            "status": "INSUFFICIENT_DATA",
            "distance_m": np.nan,
            "throttle_pct": np.nan
        }

    distances = section["Distance_m"].to_numpy()
    throttle = section["Throttle_smooth_pct"].to_numpy()

    for i in range(
        len(throttle) - PERSISTENCE_POINTS + 1
    ):

        values = throttle[
            i:i + PERSISTENCE_POINTS
        ]

        if np.all(values >= threshold):

            return {
                "status": "DETECTED",
                "distance_m": float(distances[i]),
                "throttle_pct": float(throttle[i])
            }

    return {
        "status": "NOT_REACHED",
        "distance_m": np.nan,
        "throttle_pct": np.nan
    }


def analyze_corner(data, row):

    apex_distance = float(
        row["Apex_candidate_distance_m"]
    )

    apex_index = int(
        np.argmin(
            np.abs(
                data["Distance_m"].to_numpy()
                - apex_distance
            )
        )
    )

    actual_grid_apex_distance = float(
        data.iloc[apex_index]["Distance_m"]
    )

    throttle_at_apex = float(
        data.iloc[apex_index]["Throttle_smooth_pct"]
    )

    result = {
        "Driver": row["Driver"],
        "Corner": int(row["Corner"]),
        "Apex_candidate_distance_m": round(
            apex_distance, 2
        ),
        "Throttle_at_apex_pct": round(
            throttle_at_apex, 2
        ),
        "Search_end_distance_m": round(
            apex_distance + SEARCH_DISTANCE_M, 2
        )
    }

    for label, threshold in THROTTLE_THRESHOLDS.items():

        detection = detect_threshold_crossing(
            data,
            apex_distance,
            threshold
        )

        result[f"{label}_threshold_pct"] = threshold

        result[f"{label}_status"] = detection["status"]

        result[f"{label}_distance_m"] = (
            round(detection["distance_m"], 2)
            if pd.notna(detection["distance_m"])
            else np.nan
        )

        result[f"{label}_throttle_pct"] = (
            round(detection["throttle_pct"], 2)
            if pd.notna(detection["throttle_pct"])
            else np.nan
        )

        if detection["status"] == "DETECTED":
            result[f"{label}_distance_after_apex_m"] = round(
                detection["distance_m"] - apex_distance,
                2
            )
        else:
            result[f"{label}_distance_after_apex_m"] = np.nan

    return result


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics = pd.read_csv(METRICS_FILE)

    all_results = []

    print("\nBAHRAIN 2024 THROTTLE PICKUP DETECTION V2")
    print("=" * 85)

    for driver in DRIVERS:

        print(f"\nProcessing {driver}...")

        data = load_throttle(driver)

        driver_metrics = metrics[
            metrics["Driver"] == driver
        ]

        for _, row in driver_metrics.iterrows():

            result = analyze_corner(data, row)

            all_results.append(result)

            print(
                f"T{result['Corner']}: "
                f"Apex throttle "
                f"{result['Throttle_at_apex_pct']:.1f}% | "
                f"5%: {result['Initial_throttle_status']} | "
                f"20%: {result['Meaningful_throttle_status']} | "
                f"95%: {result['Full_throttle_status']}"
            )

    output = pd.DataFrame(all_results)

    output = output.sort_values(
        ["Corner", "Driver"]
    ).reset_index(drop=True)

    output_file = (
        OUTPUT_DIR / "throttle_pickup_detection_v2.csv"
    )

    output.to_csv(
        output_file,
        index=False
    )

    print("\n" + "=" * 85)
    print("THROTTLE DETECTION V2 COMPLETED")

    for label in THROTTLE_THRESHOLDS:

        print(f"\n{label} status summary:")

        print(
            output[f"{label}_status"]
            .value_counts()
            .to_string()
        )

    print("\nTotal records:", len(output))
    print("Saved:", output_file)

    print("\nDetailed results:")

    columns = [
        "Driver",
        "Corner",
        "Throttle_at_apex_pct",
        "Initial_throttle_status",
        "Initial_throttle_distance_m",
        "Meaningful_throttle_status",
        "Meaningful_throttle_distance_m",
        "Full_throttle_status",
        "Full_throttle_distance_m"
    ]

    print(output[columns].to_string(index=False))


if __name__ == "__main__":
    main()

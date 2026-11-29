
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


def load_throttle(driver):

    path = TELEMETRY_DIR / f"{driver}_merged_telemetry.csv"

    df = pd.read_csv(path)

    df["Distance"] = pd.to_numeric(
        df["Distance"], errors="coerce"
    )

    df["Throttle"] = pd.to_numeric(
        df["Throttle"], errors="coerce"
    )

    df = (
        df.dropna(subset=["Distance", "Throttle"])
        .sort_values("Distance")
        .drop_duplicates(subset="Distance")
    )

    return df


def main():

    metrics = pd.read_csv(METRICS_FILE)

    results = []

    print("\nACCELERATION ONSET / THROTTLE VALIDATION")
    print("=" * 75)

    for driver in DRIVERS:

        throttle_data = load_throttle(driver)

        distance = throttle_data["Distance"].to_numpy()
        throttle = throttle_data["Throttle"].to_numpy()

        driver_metrics = metrics[
            metrics["Driver"] == driver
        ]

        for _, row in driver_metrics.iterrows():

            onset = row["Acceleration_onset_distance_m"]

            if pd.isna(onset):
                continue

            # Sample throttle around the detected onset.
            throttle_at_onset = np.interp(
                onset, distance, throttle
            )

            throttle_before_10m = np.interp(
                onset - 10, distance, throttle
            )

            throttle_before_20m = np.interp(
                onset - 20, distance, throttle
            )

            throttle_after_10m = np.interp(
                onset + 10, distance, throttle
            )

            throttle_after_20m = np.interp(
                onset + 20, distance, throttle
            )

            result = {
                "Driver": driver,
                "Corner": int(row["Corner"]),
                "Acceleration_onset_m": round(
                    onset, 2
                ),
                "Throttle_minus_20m_pct": round(
                    throttle_before_20m, 2
                ),
                "Throttle_minus_10m_pct": round(
                    throttle_before_10m, 2
                ),
                "Throttle_at_onset_pct": round(
                    throttle_at_onset, 2
                ),
                "Throttle_plus_10m_pct": round(
                    throttle_after_10m, 2
                ),
                "Throttle_plus_20m_pct": round(
                    throttle_after_20m, 2
                )
            }

            results.append(result)

    output = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / "acceleration_throttle_validation.csv"
    )

    output.to_csv(output_file, index=False)

    print(output.to_string(index=False))

    print("\nRecords:", len(output))
    print("Saved:", output_file)


if __name__ == "__main__":
    main()

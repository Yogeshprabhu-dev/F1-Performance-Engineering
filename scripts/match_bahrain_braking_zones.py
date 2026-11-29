
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
)

CORNERS_FILE = (
    ROOT / "data" / "external" / "circuits"
    / "bahrain_2024_corners_with_distance.csv"
)

ZONES_FILE = BASE / "corner_detection" / "combined_braking_zones.csv"

OUTPUT_DIR = BASE / "corner_detection"

# Initial maximum allowed marker-to-candidate separation.
# Used for review, not definitive corner identification.
MAX_MATCH_DISTANCE_M = 100.0


def main():
    corners = pd.read_csv(CORNERS_FILE)
    zones = pd.read_csv(ZONES_FILE)

    required_corners = {"Number", "Distance"}
    required_zones = {
        "Driver",
        "Braking_start_m",
        "Braking_end_m",
        "Minimum_speed_candidate_distance_m",
        "Minimum_speed_candidate_kmh",
    }

    if not required_corners.issubset(corners.columns):
        raise ValueError("Corner marker columns are missing.")

    if not required_zones.issubset(zones.columns):
        raise ValueError("Braking zone columns are missing.")

    if corners["Distance"].isna().any():
        raise ValueError("Corner distances contain missing values.")

    if len(corners) != 15:
        raise ValueError("Expected 15 Bahrain corner markers.")

    if not corners["Distance"].is_monotonic_increasing:
        raise ValueError("Corner distances are not increasing.")

    if zones.empty:
        raise ValueError("No braking zones available.")

    results = []

    for _, zone in zones.iterrows():
        candidate_distance = float(
            zone["Minimum_speed_candidate_distance_m"]
        )

        distances = np.abs(
            corners["Distance"].to_numpy(dtype=float)
            - candidate_distance
        )

        nearest_index = int(np.argmin(distances))
        corner = corners.iloc[nearest_index]

        error = float(distances[nearest_index])

        results.append({
            "Driver": zone["Driver"],
            "Corner": int(corner["Number"]),
            "Corner_marker_distance_m": round(
                float(corner["Distance"]), 2
            ),
            "Braking_start_m": float(zone["Braking_start_m"]),
            "Braking_end_m": float(zone["Braking_end_m"]),
            "Minimum_candidate_distance_m": candidate_distance,
            "Minimum_candidate_speed_kmh": float(
                zone["Minimum_speed_candidate_kmh"]
            ),
            "Marker_to_minimum_distance_m": round(error, 2),
            "Within_100m": error <= MAX_MATCH_DISTANCE_M
        })

    matched = pd.DataFrame(results)

    # Check for multiple candidates mapped to the same corner.
    matched["Candidates_for_same_corner"] = (
        matched.groupby(["Driver", "Corner"])["Corner"]
        .transform("size")
    )

    matched["Review_required"] = (
        ~matched["Within_100m"]
        | (matched["Candidates_for_same_corner"] > 1)
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "braking_zone_corner_matches.csv"
    matched.to_csv(output_file, index=False)

    print("\nBAHRAIN BRAKING ZONE / CORNER MATCHING")
    print("=" * 75)

    for driver in sorted(matched["Driver"].unique()):
        subset = matched[matched["Driver"] == driver]

        print(f"\nDRIVER: {driver}")
        print(
            subset[
                [
                    "Corner",
                    "Braking_start_m",
                    "Minimum_candidate_distance_m",
                    "Marker_to_minimum_distance_m",
                    "Review_required"
                ]
            ].to_string(index=False)
        )

        matched_corners = set(subset["Corner"])
        all_corners = set(corners["Number"].astype(int))

        missing = sorted(all_corners - matched_corners)

        print("\nCorners without separate detected zones:", missing)

    print("\nMatches requiring review:",
          int(matched["Review_required"].sum()))

    print("\nSaved:", output_file)
    print("\nMatching report completed.")


if __name__ == "__main__":
    main()

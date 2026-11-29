
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.cwd()

BASE = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
    / "corner_analysis"
)

PROFILE_FILE = BASE / "corner_speed_profiles.csv"
SUMMARY_FILE = BASE / "corner_speed_summary.csv"

WINDOW = 120.0
EDGE_THRESHOLD = 15.0


def main():

    profiles = pd.read_csv(PROFILE_FILE)
    summary = pd.read_csv(SUMMARY_FILE)

    required = [
        "corner_number",
        "driver",
        "RelativeDistance_m",
        "Speed"
    ]

    missing = [
        col for col in required
        if col not in profiles.columns
    ]

    if missing:
        raise ValueError(
            f"Missing profile columns: {missing}"
        )

    profiles = profiles.dropna(
        subset=["RelativeDistance_m", "Speed"]
    )

    print("\n========== CORNER PROFILE DIAGNOSTICS ==========")

    diagnostic_rows = []

    for driver in ["VER", "LEC"]:

        print(f"\n\nDRIVER: {driver}")

        driver_profiles = profiles[
            profiles["driver"] == driver
        ]

        driver_summary = summary[
            summary["driver"] == driver
        ]

        for corner in sorted(
            driver_profiles["corner_number"].unique()
        ):

            profile = driver_profiles[
                driver_profiles["corner_number"] == corner
            ].copy()

            profile = profile.sort_values(
                "RelativeDistance_m"
            )

            result = driver_summary[
                driver_summary["corner_number"] == corner
            ].iloc[0]

            minimum_row = profile.loc[
                profile["Speed"].idxmin()
            ]

            marker_row = profile.iloc[
                (profile["RelativeDistance_m"].abs()).argmin()
            ]

            minimum_position = float(
                minimum_row["RelativeDistance_m"]
            )

            minimum_speed = float(
                minimum_row["Speed"]
            )

            marker_speed = float(marker_row["Speed"])

            lower = float(
                profile["RelativeDistance_m"].min()
            )

            upper = float(
                profile["RelativeDistance_m"].max()
            )

            edge_minimum = (
                minimum_position <= -WINDOW + EDGE_THRESHOLD
                or minimum_position >= WINDOW - EDGE_THRESHOLD
            )

            diagnostic_rows.append({
                "driver": driver,
                "corner_number": int(corner),
                "profile_samples": len(profile),
                "profile_start_m": lower,
                "profile_end_m": upper,
                "marker_speed_kmh": marker_speed,
                "minimum_speed_kmh": minimum_speed,
                "minimum_position_m": minimum_position,
                "minimum_at_window_edge": edge_minimum,
                "entry_speed_kmh":
                    result["entry_speed_at_minus_100m_kmh"],
                "exit_speed_kmh":
                    result["exit_speed_at_plus_100m_kmh"]
            })

            status = (
                "CHECK EDGE MINIMUM"
                if edge_minimum
                else "Inside window"
            )

            print(
                f"Corner {int(corner):02d} | "
                f"Samples: {len(profile):3d} | "
                f"Marker: {marker_speed:7.2f} km/h | "
                f"Minimum: {minimum_speed:7.2f} km/h | "
                f"At: {minimum_position:7.2f} m | "
                f"{status}"
            )

    diagnostic = pd.DataFrame(diagnostic_rows)

    output_file = BASE / "corner_profile_diagnostics.csv"
    diagnostic.to_csv(output_file, index=False)

    print("\n========== DIAGNOSTIC SUMMARY ==========")

    for driver in ["VER", "LEC"]:

        data = diagnostic[
            diagnostic["driver"] == driver
        ]

        edge_count = int(
            data["minimum_at_window_edge"].sum()
        )

        print(f"\n{driver}")
        print(f"Total corners: {len(data)}")
        print(f"Edge minima: {edge_count}")
        print(
            "Average samples per corner: "
            f"{data['profile_samples'].mean():.1f}"
        )

    print(f"\nSaved: {output_file}")
    print("\nDiagnostics completed.")


if __name__ == "__main__":
    main()

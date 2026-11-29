
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scripts.detect_bahrain_corner_phases import load_and_resample


ROOT = Path(__file__).resolve().parents[1]

BASE = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
)

CORNERS_FILE = (
    ROOT / "data" / "external" / "circuits"
    / "bahrain_2024_corners_with_distance.csv"
)

MATCHES_FILE = (
    BASE / "corner_detection"
    / "braking_zone_corner_matches.csv"
)

OUTPUT_DIR = (
    ROOT / "reports" / "corner_detection"
    / "bahrain_2024_qualifying"
)

DRIVERS = ["VER", "LEC"]
WINDOW_M = 150

DRIVER_COLORS = {
    "VER": "tab:blue",
    "LEC": "tab:orange"
}


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    corners = pd.read_csv(CORNERS_FILE)
    matches = pd.read_csv(MATCHES_FILE)

    telemetry = {
        driver: load_and_resample(driver)
        for driver in DRIVERS
    }

    fig, axes = plt.subplots(
        5, 3,
        figsize=(20, 22)
    )

    axes = axes.flatten()

    for index, (_, corner) in enumerate(
        corners.sort_values("Number").iterrows()
    ):

        ax = axes[index]

        corner_number = int(corner["Number"])
        marker_distance = float(corner["Distance"])

        start = marker_distance - WINDOW_M
        end = marker_distance + WINDOW_M

        # Plot driver speed profiles.
        for driver in DRIVERS:

            data = telemetry[driver]

            section = data[
                (data["Distance_m"] >= start)
                & (data["Distance_m"] <= end)
            ].copy()

            section["Relative_distance_m"] = (
                section["Distance_m"] - marker_distance
            )

            ax.plot(
                section["Relative_distance_m"],
                section["Speed_smooth_kmh"],
                color=DRIVER_COLORS[driver],
                label=driver,
                linewidth=1.8
            )

        # Only use candidates assigned to this exact corner.
        corner_matches = matches[
            matches["Corner"] == corner_number
        ]

        for _, match in corner_matches.iterrows():

            driver = match["Driver"]

            color = DRIVER_COLORS.get(
                driver,
                "black"
            )

            braking_start_relative = (
                float(match["Braking_start_m"])
                - marker_distance
            )

            minimum_relative = (
                float(match["Minimum_candidate_distance_m"])
                - marker_distance
            )

            minimum_speed = float(
                match["Minimum_candidate_speed_kmh"]
            )

            # Braking-start marker.
            ax.axvline(
                braking_start_relative,
                color=color,
                linestyle=":",
                linewidth=1.5,
                alpha=0.85
            )

            # Minimum-speed candidate.
            ax.scatter(
                minimum_relative,
                minimum_speed,
                color=color,
                marker="x",
                s=65,
                linewidths=2,
                zorder=5
            )

        # FastF1 corner marker.
        ax.axvline(
            0,
            color="black",
            linestyle="--",
            linewidth=1.2
        )

        ax.set_title(f"T{corner_number}")
        ax.set_xlabel("Distance from corner marker (m)")
        ax.set_ylabel("Speed (km/h)")
        ax.grid(True, alpha=0.25)

    for index in range(len(corners), len(axes)):
        fig.delaxes(axes[index])

    # Custom legend.
    from matplotlib.lines import Line2D

    legend_items = [
        Line2D(
            [0], [0],
            color=DRIVER_COLORS["VER"],
            label="VER speed / detection"
        ),
        Line2D(
            [0], [0],
            color=DRIVER_COLORS["LEC"],
            label="LEC speed / detection"
        ),
        Line2D(
            [0], [0],
            color="black",
            linestyle="--",
            label="Corner marker"
        ),
        Line2D(
            [0], [0],
            color="grey",
            linestyle=":",
            label="Braking start"
        ),
        Line2D(
            [0], [0],
            color="grey",
            marker="x",
            linestyle="None",
            label="Minimum-speed candidate"
        )
    ]

    fig.legend(
        handles=legend_items,
        loc="upper center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.995)
    )

    fig.suptitle(
        "Bahrain 2024 Qualifying: Corrected Corner Detection Validation\n"
        "Each braking candidate is displayed only in its assigned corner",
        fontsize=16,
        y=1.01
    )

    fig.tight_layout(rect=[0, 0, 1, 0.975])

    output_file = (
        OUTPUT_DIR
        / "02_corrected_corner_detection_validation.png"
    )

    fig.savefig(
        output_file,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nCorrected corner validation plot generated.")
    print("Corner panels:", len(corners))
    print("Matched candidates:", len(matches))
    print("Output:", output_file)


if __name__ == "__main__":
    main()

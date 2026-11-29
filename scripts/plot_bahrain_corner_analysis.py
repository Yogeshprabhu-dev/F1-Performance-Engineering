
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path.cwd()

DATA_DIR = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
    / "corner_analysis"
)

OUTPUT_DIR = (
    ROOT / "reports" / "corner_analysis"
    / "bahrain_2024_qualifying"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_FILE = DATA_DIR / "fastf1_corner_speed_summary.csv"
PROFILE_FILE = DATA_DIR / "fastf1_corner_speed_profiles.csv"


def load_data():

    summary = pd.read_csv(SUMMARY_FILE)
    profiles = pd.read_csv(PROFILE_FILE)

    required_summary = [
        "driver",
        "corner_number",
        "marker_speed_kmh",
        "minimum_speed_kmh"
    ]

    required_profiles = [
        "driver",
        "corner_number",
        "RelativeDistance_m",
        "Speed"
    ]

    for column in required_summary:
        if column not in summary.columns:
            raise ValueError(
                f"Missing summary column: {column}"
            )

    for column in required_profiles:
        if column not in profiles.columns:
            raise ValueError(
                f"Missing profile column: {column}"
            )

    return summary, profiles


def plot_speed_profiles(profiles):

    fig, axes = plt.subplots(
        5,
        3,
        figsize=(18, 20)
    )

    axes = axes.flatten()

    for corner in range(1, 16):

        ax = axes[corner - 1]

        for driver in ["VER", "LEC"]:

            data = profiles[
                (profiles["corner_number"] == corner)
                & (profiles["driver"] == driver)
            ].sort_values("RelativeDistance_m")

            if data.empty:
                continue

            ax.plot(
                data["RelativeDistance_m"],
                data["Speed"],
                marker=".",
                markersize=3,
                linewidth=1.5,
                label=driver
            )

        ax.axvline(
            0,
            linestyle="--",
            linewidth=1
        )

        ax.set_title(f"Corner {corner}")
        ax.set_xlabel("Distance from corner marker (m)")
        ax.set_ylabel("Speed (km/h)")
        ax.grid(True, alpha=0.3)

        if corner == 1:
            ax.legend()

    fig.suptitle(
        "Bahrain 2024 Qualifying: Corner Speed Profiles",
        fontsize=16
    )

    fig.tight_layout(rect=[0, 0, 1, 0.98])

    path = OUTPUT_DIR / "01_corner_speed_profiles.png"

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {path}")


def plot_minimum_speed_comparison(summary):

    data = summary.pivot(
        index="corner_number",
        columns="driver",
        values="minimum_speed_kmh"
    )

    data = data.sort_index()

    x = np.arange(len(data))
    width = 0.38

    fig, ax = plt.subplots(figsize=(15, 7))

    ax.bar(
        x - width / 2,
        data["VER"],
        width,
        label="Verstappen"
    )

    ax.bar(
        x + width / 2,
        data["LEC"],
        width,
        label="Leclerc"
    )

    ax.set_title(
        "Bahrain 2024: Minimum Speed by Corner"
    )

    ax.set_xlabel("Corner")
    ax.set_ylabel("Minimum speed (km/h)")

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"T{i}" for i in data.index]
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    ax.legend()

    fig.tight_layout()

    path = OUTPUT_DIR / "02_minimum_speed_comparison.png"

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {path}")


def plot_marker_speed_comparison(summary):

    data = summary.pivot(
        index="corner_number",
        columns="driver",
        values="marker_speed_kmh"
    )

    data = data.sort_index()

    x = np.arange(len(data))
    width = 0.38

    fig, ax = plt.subplots(figsize=(15, 7))

    ax.bar(
        x - width / 2,
        data["VER"],
        width,
        label="Verstappen"
    )

    ax.bar(
        x + width / 2,
        data["LEC"],
        width,
        label="Leclerc"
    )

    ax.set_title(
        "Bahrain 2024: Speed at Circuit Corner Markers"
    )

    ax.set_xlabel("Corner")
    ax.set_ylabel("Marker speed (km/h)")

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"T{i}" for i in data.index]
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    ax.legend()

    fig.tight_layout()

    path = OUTPUT_DIR / "03_corner_marker_speed_comparison.png"

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {path}")


def main():

    print("\nGenerating Bahrain corner analysis plots...")

    summary, profiles = load_data()

    print(f"Summary records: {len(summary)}")
    print(f"Profile records: {len(profiles)}")

    plot_speed_profiles(profiles)
    plot_minimum_speed_comparison(summary)
    plot_marker_speed_comparison(summary)

    print("\nAll corner analysis plots generated successfully.")


if __name__ == "__main__":
    main()

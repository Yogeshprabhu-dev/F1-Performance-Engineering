
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scripts.detect_bahrain_corner_phases import load_and_resample


ROOT = Path(__file__).resolve().parents[1]

BASE = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
)

TELEMETRY_DIR = BASE / "position_telemetry"

METRICS_FILE = BASE / "corner_detection" / "corner_phase_metrics.csv"
PICKUP_FILE = BASE / "corner_detection" / "throttle_pickup_detection.csv"

OUTPUT_DIR = ROOT / "reports" / "corner_detection" / "bahrain_2024_qualifying"

DRIVERS = ["VER", "LEC"]
WINDOW_BEFORE_M = 100
WINDOW_AFTER_M = 150


def load_throttle(driver):

    path = TELEMETRY_DIR / f"{driver}_merged_telemetry.csv"
    df = pd.read_csv(path)

    df["Distance"] = pd.to_numeric(df["Distance"], errors="coerce")
    df["Throttle"] = pd.to_numeric(df["Throttle"], errors="coerce")

    df = df.dropna(subset=["Distance", "Throttle"])
    df = df.sort_values("Distance").drop_duplicates("Distance")

    return df


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(METRICS_FILE)
    pickups = pd.read_csv(PICKUP_FILE)

    fig, axes = plt.subplots(8, 1, figsize=(16, 25))

    for index, corner in enumerate(sorted(metrics["Corner"].unique())):

        ax = axes[index]
        ax2 = ax.twinx()

        for driver in DRIVERS:

            row = metrics[
                (metrics["Driver"] == driver)
                & (metrics["Corner"] == corner)
            ].iloc[0]

            apex = float(row["Apex_candidate_distance_m"])

            throttle_df = load_throttle(driver)
            speed_df = load_and_resample(driver)

            start = apex - WINDOW_BEFORE_M
            end = apex + WINDOW_AFTER_M

            throttle_section = throttle_df[
                (throttle_df["Distance"] >= start)
                & (throttle_df["Distance"] <= end)
            ]

            speed_section = speed_df[
                (speed_df["Distance_m"] >= start)
                & (speed_df["Distance_m"] <= end)
            ]

            pickup_row = pickups[
                (pickups["Driver"] == driver)
                & (pickups["Corner"] == corner)
            ].iloc[0]

            pickup = pickup_row["pickup_distance_m"]

            ax.plot(
                throttle_section["Distance"] - apex,
                throttle_section["Throttle"],
                label=f"{driver} throttle",
                linewidth=1.5
            )

            ax2.plot(
                speed_section["Distance_m"] - apex,
                speed_section["Speed_smooth_kmh"],
                linestyle="--",
                label=f"{driver} speed"
            )

            if pd.notna(pickup):
                ax.axvline(
                    pickup - apex,
                    linestyle=":",
                    alpha=0.7
                )

        ax.axvline(0, color="black", linestyle="-.", label="Apex candidate")
        ax.set_title(f"T{corner}")
        ax.set_ylabel("Throttle (%)")
        ax2.set_ylabel("Speed (km/h)")
        ax.set_xlabel("Distance from minimum-speed candidate (m)")
        ax.grid(True, alpha=0.25)

        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()

        ax.legend(
            handles1 + handles2,
            labels1 + labels2,
            loc="upper right",
            fontsize=8,
            ncol=2
        )

    fig.suptitle(
        "Bahrain 2024: Throttle and Speed Validation",
        fontsize=16
    )

    fig.tight_layout(rect=[0, 0, 1, 0.98])

    output = OUTPUT_DIR / "03_throttle_speed_validation.png"

    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("Throttle and speed validation plot generated.")
    print("Corners:", 8)
    print("Output:", output)


if __name__ == "__main__":
    main()

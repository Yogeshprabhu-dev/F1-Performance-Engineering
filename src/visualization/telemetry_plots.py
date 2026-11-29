
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def create_telemetry_plots(
    comparison: pd.DataFrame,
    output_dir: Path
):
    output_dir.mkdir(parents=True, exist_ok=True)

    distance = comparison["Distance"]

    def save_plot(filename):
        plt.tight_layout()
        plt.savefig(
            output_dir / filename,
            dpi=200,
            bbox_inches="tight"
        )
        plt.close()

    # 1. Speed comparison
    plt.figure(figsize=(14, 5))

    plt.plot(
        distance,
        comparison["VER_Speed"],
        label="Verstappen"
    )

    plt.plot(
        distance,
        comparison["LEC_Speed"],
        label="Leclerc"
    )

    plt.xlabel("Distance (m)")
    plt.ylabel("Speed (km/h)")
    plt.title("Bahrain 2024 Qualifying - Speed Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)

    save_plot("01_speed_comparison.png")

    # 2. Speed difference
    plt.figure(figsize=(14, 5))

    plt.plot(
        distance,
        comparison["Delta_Speed"],
        label="VER - LEC"
    )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Distance (m)")
    plt.ylabel("Speed Difference (km/h)")
    plt.title("Speed Difference Across Track Distance")
    plt.grid(True, alpha=0.3)
    plt.legend()

    save_plot("02_speed_delta.png")

    # 3. Throttle comparison
    plt.figure(figsize=(14, 5))

    plt.plot(
        distance,
        comparison["VER_Throttle"],
        label="Verstappen"
    )

    plt.plot(
        distance,
        comparison["LEC_Throttle"],
        label="Leclerc"
    )

    plt.xlabel("Distance (m)")
    plt.ylabel("Throttle (%)")
    plt.title("Throttle Application Comparison")
    plt.ylim(-5, 105)
    plt.legend()
    plt.grid(True, alpha=0.3)

    save_plot("03_throttle_comparison.png")

    # 4. RPM comparison
    plt.figure(figsize=(14, 5))

    plt.plot(
        distance,
        comparison["VER_RPM"],
        label="Verstappen"
    )

    plt.plot(
        distance,
        comparison["LEC_RPM"],
        label="Leclerc"
    )

    plt.xlabel("Distance (m)")
    plt.ylabel("Engine RPM")
    plt.title("RPM Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)

    save_plot("04_rpm_comparison.png")

    # 5. Gear comparison
    plt.figure(figsize=(14, 5))

    plt.step(
        distance,
        comparison["VER_nGear"],
        where="mid",
        label="Verstappen"
    )

    plt.step(
        distance,
        comparison["LEC_nGear"],
        where="mid",
        label="Leclerc"
    )

    plt.xlabel("Distance (m)")
    plt.ylabel("Gear")
    plt.title("Gear Selection Comparison")
    plt.yticks(range(1, 9))
    plt.legend()
    plt.grid(True, alpha=0.3)

    save_plot("05_gear_comparison.png")

    # 6. Brake and DRS comparison
    for channel, title, filename in [
        ("Brake", "Brake Application", "06_brake_comparison.png"),
        ("DRS", "DRS Activation", "07_drs_comparison.png")
    ]:
        plt.figure(figsize=(14, 4))

        plt.step(
            distance,
            comparison[f"VER_{channel}"].astype(int),
            where="mid",
            label="Verstappen"
        )

        plt.step(
            distance,
            comparison[f"LEC_{channel}"].astype(int),
            where="mid",
            label="Leclerc"
        )

        plt.xlabel("Distance (m)")
        plt.ylabel(channel)
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)

        save_plot(filename)

    print("\nAll telemetry visualizations generated.")

    for file in sorted(output_dir.glob("*.png")):
        print(file.name)


from pathlib import Path

import fastf1
import pandas as pd

from src.data_collection.fastf1_config import configure_fastf1


ROOT = Path.cwd()

SAVED_TELEMETRY_DIR = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
    / "position_telemetry"
)


def main():

    print("\nInspecting FastF1 circuit distance data...")

    configure_fastf1()

    session = fastf1.get_session(
        2024,
        1,
        "Q"
    )

    print("\nLoading session with telemetry enabled...")

    session.load(
        telemetry=True,
        weather=False,
        messages=False
    )

    print("\nExtracting circuit information...")

    circuit_info = session.get_circuit_info()
    corners = circuit_info.corners.copy()

    print("\n========== CIRCUIT CORNER COLUMNS ==========")
    print(corners.columns.tolist())

    print("\n========== CIRCUIT CORNER DISTANCES ==========")

    if "Distance" in corners.columns:

        print(
            corners[
                ["Number", "X", "Y", "Distance"]
            ].to_string(index=False)
        )

        valid = corners["Distance"].dropna()

        print("\nValid corner distances:", len(valid))
        print("Missing corner distances:", corners["Distance"].isna().sum())

        if not valid.empty:
            print("Minimum distance:", valid.min())
            print("Maximum distance:", valid.max())
            print("Monotonic by corner number:", valid.is_monotonic_increasing)

    else:
        print("FastF1 did not return a Distance column.")

    print("\n========== SAVED TELEMETRY COLUMNS ==========")

    for driver in ["VER", "LEC"]:

        path = (
            SAVED_TELEMETRY_DIR
            / f"{driver}_merged_telemetry.csv"
        )

        df = pd.read_csv(path)

        print(f"\n{driver}")
        print("Columns:", df.columns.tolist())

        if "Distance" in df.columns:

            distance = pd.to_numeric(
                df["Distance"],
                errors="coerce"
            ).dropna()

            print("Distance values available:", len(distance))

            if not distance.empty:
                print("Minimum:", distance.min())
                print("Maximum:", distance.max())
                print(
                    "Monotonic:",
                    distance.is_monotonic_increasing
                )

        else:
            print("No Distance column in saved telemetry.")

    print("\nInspection completed.")


if __name__ == "__main__":
    main()


from pathlib import Path
import json

import fastf1
import pandas as pd

from src.data_collection.fastf1_config import configure_fastf1


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

YEAR = 2024
ROUND = 1
SESSION_NAME = "Q"

ROOT = Path.cwd()

TELEMETRY_DIR = (
    ROOT
    / "data"
    / "processed"
    / "2024"
    / "01_Bahrain_Grand_Prix"
    / "Qualifying"
    / "position_telemetry"
)

OUTPUT_DIR = ROOT / "data" / "external" / "circuits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "bahrain_2024_corners.csv"
JSON_PATH = OUTPUT_DIR / "bahrain_2024_corners.json"


# --------------------------------------------------
# LOAD CIRCUIT INFORMATION
# --------------------------------------------------

def load_circuit_corners():

    print("\nLoading FastF1 configuration...")
    configure_fastf1()

    print("Loading Bahrain 2024 qualifying session...")

    session = fastf1.get_session(
        YEAR,
        ROUND,
        SESSION_NAME
    )

    session.load(
        telemetry=False,
        weather=False,
        messages=False
    )

    print("Extracting circuit corner information...")

    circuit_info = session.get_circuit_info()
    corners = circuit_info.corners.copy()

    if corners.empty:
        raise ValueError("FastF1 returned no circuit corners.")

    required_columns = ["Number", "X", "Y"]

    missing = [
        col for col in required_columns
        if col not in corners.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required corner columns: {missing}"
        )

    return corners


# --------------------------------------------------
# INSPECT TELEMETRY COORDINATES
# --------------------------------------------------

def load_telemetry_bounds():

    bounds = {}

    for driver in ["VER", "LEC"]:

        path = (
            TELEMETRY_DIR
            / f"{driver}_merged_telemetry.csv"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Telemetry file not found: {path}"
            )

        df = pd.read_csv(path)

        if not {"X", "Y"}.issubset(df.columns):
            raise ValueError(
                f"{driver} telemetry does not contain X and Y."
            )

        x = pd.to_numeric(df["X"], errors="coerce").dropna()
        y = pd.to_numeric(df["Y"], errors="coerce").dropna()

        bounds[driver] = {
            "x_min": x.min(),
            "x_max": x.max(),
            "y_min": y.min(),
            "y_max": y.max()
        }

    return bounds


# --------------------------------------------------
# COMPARE COORDINATE SCALES
# --------------------------------------------------

def inspect_coordinate_scales(corners, telemetry_bounds):

    print("\n========== COORDINATE SCALE CHECK ==========")

    corner_x = pd.to_numeric(
        corners["X"], errors="coerce"
    ).dropna()

    corner_y = pd.to_numeric(
        corners["Y"], errors="coerce"
    ).dropna()

    for driver, bounds in telemetry_bounds.items():

        print(f"\n{driver} telemetry bounds in metres:")
        print(
            f"X: {bounds['x_min']:.2f} to "
            f"{bounds['x_max']:.2f}"
        )
        print(
            f"Y: {bounds['y_min']:.2f} to "
            f"{bounds['y_max']:.2f}"
        )

    print("\nFastF1 corner coordinate ranges:")

    print(
        f"Raw X: {corner_x.min():.2f} to "
        f"{corner_x.max():.2f}"
    )
    print(
        f"Raw Y: {corner_y.min():.2f} to "
        f"{corner_y.max():.2f}"
    )

    print("\nCompare possible coordinate conversions:")

    for scale in [1.0, 10.0]:

        print(f"\nDividing corner X/Y by {scale}:")

        print(
            f"X: {corner_x.min() / scale:.2f} to "
            f"{corner_x.max() / scale:.2f}"
        )
        print(
            f"Y: {corner_y.min() / scale:.2f} to "
            f"{corner_y.max() / scale:.2f}"
        )

    print(
        "\nDo not select a conversion factor from ranges alone. "
        "We will verify coordinate alignment before matching corners."
    )


# --------------------------------------------------
# SAVE CORNER DATA
# --------------------------------------------------

def save_corner_data(corners):

    output = corners.copy()

    output["Number"] = pd.to_numeric(
        output["Number"], errors="coerce"
    )

    output["X"] = pd.to_numeric(
        output["X"], errors="coerce"
    )

    output["Y"] = pd.to_numeric(
        output["Y"], errors="coerce"
    )

    output = output.dropna(
        subset=["Number", "X", "Y"]
    ).sort_values("Number")

    output.to_csv(CSV_PATH, index=False)

    records = output.to_dict(orient="records")

    with open(JSON_PATH, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=4, default=str)

    print("\n========== BAHRAIN CORNER SUMMARY ==========")

    print(f"Total corners: {len(output)}")
    print(f"CSV saved: {CSV_PATH}")
    print(f"JSON saved: {JSON_PATH}")

    print("\nCorner table:")

    display_columns = [
        col for col in
        ["Number", "Letter", "X", "Y", "Angle", "Distance"]
        if col in output.columns
    ]

    print(
        output[display_columns].to_string(index=False)
    )

    return output


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nStarting Bahrain corner extraction...")

    corners = load_circuit_corners()

    telemetry_bounds = load_telemetry_bounds()

    inspect_coordinate_scales(
        corners,
        telemetry_bounds
    )

    save_corner_data(corners)

    print("\nCorner extraction completed successfully.")


if __name__ == "__main__":
    main()

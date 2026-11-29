
from pathlib import Path

import fastf1
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache"

OUTPUT_DIR = ROOT / "data" / "external" / "circuits"

OUTPUT_FILE = OUTPUT_DIR / "bahrain_2024_corners_with_distance.csv"


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fastf1.Cache.configure(cache_dir=str(CACHE_DIR))

    print("Loading Bahrain 2024 Qualifying session...")

    session = fastf1.get_session(2024, 1, "Q")

    session.load(
        telemetry=True,
        weather=False,
        messages=False
    )

    print("Extracting circuit corner information...")

    circuit_info = session.get_circuit_info()
    corners = circuit_info.corners.copy()

    required_columns = [
        "X",
        "Y",
        "Number",
        "Letter",
        "Angle",
        "Distance"
    ]

    missing = [
        column for column in required_columns
        if column not in corners.columns
    ]

    if missing:
        raise ValueError(f"Missing corner columns: {missing}")

    corners = corners[required_columns].copy()

    corners["Distance"] = pd.to_numeric(
        corners["Distance"],
        errors="coerce"
    )

    print("\nCorner marker validation:")
    print("Total corners:", len(corners))
    print("Valid distances:", corners["Distance"].notna().sum())
    print("Missing distances:", corners["Distance"].isna().sum())

    if corners["Distance"].isna().any():
        raise ValueError(
            "Some corner distances are still missing. "
            "Do not use this file for corner matching."
        )

    corners = corners.sort_values("Number").reset_index(drop=True)

    corners.to_csv(OUTPUT_FILE, index=False)

    print("\nCorrected corner markers:")
    print(corners.to_string(index=False))

    print("\nSaved:", OUTPUT_FILE)
    print("\nCorner marker extraction completed successfully.")


if __name__ == "__main__":
    main()

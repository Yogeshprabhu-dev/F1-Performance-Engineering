
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()
SCALE = 10.0

CORNER_FILE = (
    ROOT / "data" / "external" / "circuits"
    / "bahrain_2024_corners.csv"
)

TELEMETRY_DIR = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
    / "position_telemetry"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
    / "corner_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "corner_sequence_validation.csv"

WINDOW_METRES = 120.0


def load_corners():

    corners = pd.read_csv(CORNER_FILE)

    corners = corners.dropna(
        subset=["Number", "X", "Y"]
    ).copy()

    corners["Number"] = corners["Number"].astype(int)
    corners["X_m"] = corners["X"] / SCALE
    corners["Y_m"] = corners["Y"] / SCALE

    return corners.sort_values("Number").reset_index(drop=True)


def load_telemetry(driver):

    path = TELEMETRY_DIR / f"{driver}_merged_telemetry.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    for column in ["X", "Y"]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = df.dropna(subset=["X", "Y"]).copy()

    # Preserve the original chronological sample order.
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(
            df["Date"], errors="coerce"
        )
        df = df.sort_values("Date")

    elif "Time" in df.columns:
        df["Time"] = pd.to_timedelta(
            df["Time"], errors="coerce"
        )
        df = df.sort_values("Time")

    df = df.reset_index(drop=True)

    df["X_m"] = df["X"] / SCALE
    df["Y_m"] = df["Y"] / SCALE

    dx = df["X_m"].diff().fillna(0)
    dy = df["Y_m"].diff().fillna(0)

    df["StepDistance_m"] = np.hypot(dx, dy)
    df["PathDistance_m"] = df["StepDistance_m"].cumsum()

    return df


def match_corner_markers(corners, telemetry, driver):

    telemetry_xy = telemetry[
        ["X_m", "Y_m"]
    ].to_numpy()

    records = []

    for _, corner in corners.iterrows():

        target = np.array([
            corner["X_m"],
            corner["Y_m"]
        ])

        distances = np.linalg.norm(
            telemetry_xy - target,
            axis=1
        )

        index = int(np.argmin(distances))

        sample = telemetry.iloc[index]

        records.append({
            "driver": driver,
            "corner_number": int(corner["Number"]),
            "sample_index": index,
            "path_distance_m": sample["PathDistance_m"],
            "match_error_m": distances[index],
            "sample_x_m": sample["X_m"],
            "sample_y_m": sample["Y_m"]
        })

    return pd.DataFrame(records)


def add_sequence_metrics(matches):

    matches = matches.sort_values(
        "path_distance_m"
    ).reset_index(drop=True)

    matches["lap_order"] = np.arange(1, len(matches) + 1)

    matches["previous_corner"] = (
        matches["corner_number"].shift(1)
    )

    matches["distance_from_previous_corner_m"] = (
        matches["path_distance_m"].diff()
    )

    matches["current_window_start_m"] = (
        matches["path_distance_m"] - WINDOW_METRES
    )

    matches["current_window_end_m"] = (
        matches["path_distance_m"] + WINDOW_METRES
    )

    # A gap below 240 m means two +/-120 m windows overlap.
    matches["window_overlaps_previous"] = (
        matches["distance_from_previous_corner_m"]
        < 2 * WINDOW_METRES
    )

    matches["corner_order_matches_number"] = (
        matches["corner_number"]
        == matches["lap_order"]
    )

    return matches


def main():

    print("\nStarting Bahrain corner sequence validation...")

    corners = load_corners()

    all_results = []

    for driver in ["VER", "LEC"]:

        print(f"\nProcessing {driver}...")

        telemetry = load_telemetry(driver)

        print(f"Telemetry samples: {len(telemetry)}")
        print(
            "Reconstructed lap distance: "
            f"{telemetry['PathDistance_m'].iloc[-1]:.2f} m"
        )

        matches = match_corner_markers(
            corners,
            telemetry,
            driver
        )

        matches = add_sequence_metrics(matches)

        all_results.append(matches)

        print("\nCorner order along recorded lap:")

        print(
            matches[
                [
                    "lap_order",
                    "corner_number",
                    "path_distance_m",
                    "match_error_m",
                    "distance_from_previous_corner_m",
                    "window_overlaps_previous"
                ]
            ].round(2).to_string(index=False)
        )

        print("\nSequence checks:")

        print(
            "Corner number order matches lap order:",
            bool(matches["corner_order_matches_number"].all())
        )

        print(
            "Markers with overlapping 240 m windows:",
            int(matches["window_overlaps_previous"].sum())
        )

        print(
            "Maximum marker matching error:",
            f"{matches['match_error_m'].max():.2f} m"
        )

    output = pd.concat(
        all_results,
        ignore_index=True
    )

    output.to_csv(OUTPUT_FILE, index=False)

    print("\n========== FINAL VALIDATION ==========")
    print(f"Total markers: {len(output)}")
    print(f"Expected markers: {len(corners) * 2}")
    print(f"Saved: {OUTPUT_FILE}")

    print("\nCorner sequence validation completed.")


if __name__ == "__main__":
    main()

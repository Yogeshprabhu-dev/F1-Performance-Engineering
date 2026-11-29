
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix" / "Qualifying"
)

TELEMETRY_DIR = BASE / "position_telemetry"

MATCHES_FILE = (
    BASE / "corner_detection"
    / "braking_zone_corner_matches.csv"
)

OUTPUT_DIR = BASE / "corner_detection"

DRIVERS = ["VER", "LEC"]

SEGMENT_LENGTHS_M = [50.0, 100.0]


def load_telemetry_with_time(driver):
    """Load distance and timestamp data for one driver."""

    path = (
        TELEMETRY_DIR
        / f"{driver}_merged_telemetry.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = ["Distance"]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{driver}: Missing columns {missing}"
        )

    df["Distance"] = pd.to_numeric(
        df["Distance"], errors="coerce"
    )

    # Prefer absolute telemetry timestamps.
    if "Date" in df.columns:

        dates = pd.to_datetime(
            df["Date"],
            errors="coerce",
            utc=True
        )

        if dates.notna().all():
            df["ElapsedTime_s"] = (
                dates - dates.iloc[0]
            ).dt.total_seconds()

            time_source = "Date"

        else:
            df["ElapsedTime_s"] = np.nan
            time_source = None

    else:
        df["ElapsedTime_s"] = np.nan
        time_source = None

    # Fallback to FastF1 Time if Date is unavailable.
    if time_source is None:

        if "Time" not in df.columns:
            raise ValueError(
                f"{driver}: Neither valid Date nor Time available."
            )

        time_values = pd.to_timedelta(
            df["Time"],
            errors="coerce"
        )

        if time_values.isna().any():
            raise ValueError(
                f"{driver}: Could not parse all Time values."
            )

        df["ElapsedTime_s"] = (
            time_values - time_values.iloc[0]
        ).dt.total_seconds()

        time_source = "Time"

    df = df.dropna(
        subset=["Distance", "ElapsedTime_s"]
    )

    df = (
        df.sort_values("Distance")
        .drop_duplicates(subset="Distance")
        .reset_index(drop=True)
    )

    if len(df) < 20:
        raise ValueError(
            f"{driver}: Insufficient telemetry records."
        )

    distance = df["Distance"].to_numpy()
    elapsed = df["ElapsedTime_s"].to_numpy()

    if not np.all(np.diff(distance) > 0):
        raise ValueError(
            f"{driver}: Distance is not strictly increasing."
        )

    if not np.all(np.diff(elapsed) > 0):
        raise ValueError(
            f"{driver}: Time is not strictly increasing "
            "with distance. Check telemetry alignment."
        )

    print(
        f"{driver}: {len(df)} samples | "
        f"Time source: {time_source} | "
        f"Distance: {distance.min():.2f} to "
        f"{distance.max():.2f} m"
    )

    return {
        "distance": distance,
        "elapsed": elapsed,
        "time_source": time_source
    }


def interpolate_elapsed_time(telemetry, target_distance):
    """Interpolate elapsed time at a common track distance."""

    distance = telemetry["distance"]
    elapsed = telemetry["elapsed"]

    if target_distance < distance.min():
        raise ValueError(
            f"Distance {target_distance:.2f} m is before "
            "available telemetry."
        )

    if target_distance > distance.max():
        raise ValueError(
            f"Distance {target_distance:.2f} m is after "
            "available telemetry."
        )

    return float(
        np.interp(
            target_distance,
            distance,
            elapsed
        )
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    matches = pd.read_csv(MATCHES_FILE)

    telemetry = {
        driver: load_telemetry_with_time(driver)
        for driver in DRIVERS
    }

    results = []

    print("\nBAHRAIN 2024 CORNER SEGMENT TIME ANALYSIS")
    print("=" * 85)

    for corner in sorted(matches["Corner"].unique()):

        corner_data = matches[
            matches["Corner"] == corner
        ]

        if set(corner_data["Driver"]) != set(DRIVERS):
            print(
                f"Skipping T{corner}: "
                "Both drivers are required."
            )
            continue

        ver = corner_data[
            corner_data["Driver"] == "VER"
        ].iloc[0]

        lec = corner_data[
            corner_data["Driver"] == "LEC"
        ].iloc[0]

        # Common comparison boundaries.
        common_start = max(
            float(ver["Braking_start_m"]),
            float(lec["Braking_start_m"])
        )

        common_apex = (
            float(ver["Minimum_candidate_distance_m"])
            + float(lec["Minimum_candidate_distance_m"])
        ) / 2.0

        if common_apex <= common_start:
            print(
                f"Skipping T{corner}: Invalid comparison boundaries."
            )
            continue

        common_end_100 = common_apex + 100.0

        if common_end_100 >= min(
            telemetry["VER"]["distance"].max(),
            telemetry["LEC"]["distance"].max()
        ):
            print(
                f"Skipping T{corner}: Insufficient telemetry "
                "for the 100m endpoint."
            )
            continue

        print(
            f"\nT{corner}: "
            f"Start={common_start:.2f} m | "
            f"Shared reference={common_apex:.2f} m"
        )

        for driver in DRIVERS:

            data = telemetry[driver]

            start_time = interpolate_elapsed_time(
                data,
                common_start
            )

            apex_time = interpolate_elapsed_time(
                data,
                common_apex
            )

            time_50 = interpolate_elapsed_time(
                data,
                common_apex + 50.0
            )

            time_100 = interpolate_elapsed_time(
                data,
                common_apex + 100.0
            )

            record = {
                "Driver": driver,
                "Corner": int(corner),
                "Common_start_distance_m": round(
                    common_start, 2
                ),
                "Shared_apex_reference_m": round(
                    common_apex, 2
                ),
                "Segment_end_50m_distance_m": round(
                    common_apex + 50.0, 2
                ),
                "Segment_end_100m_distance_m": round(
                    common_apex + 100.0, 2
                ),
                "Start_to_apex_time_s": round(
                    apex_time - start_time, 4
                ),
                "Apex_to_50m_time_s": round(
                    time_50 - apex_time, 4
                ),
                "Apex_to_100m_time_s": round(
                    time_100 - apex_time, 4
                ),
                "Total_start_to_100m_time_s": round(
                    time_100 - start_time, 4
                ),
                "Time_source": data["time_source"]
            }

            results.append(record)

            print(
                f"  {driver}: "
                f"Start-to-reference="
                f"{record['Start_to_apex_time_s']:.4f}s | "
                f"Reference-to-100m="
                f"{record['Apex_to_100m_time_s']:.4f}s | "
                f"Total="
                f"{record['Total_start_to_100m_time_s']:.4f}s"
            )

    output = pd.DataFrame(results)

    if output.empty:
        raise ValueError(
            "No segment results were generated."
        )

    # Create a side-by-side comparison.
    metrics = [
        "Start_to_apex_time_s",
        "Apex_to_50m_time_s",
        "Apex_to_100m_time_s",
        "Total_start_to_100m_time_s"
    ]

    comparison = output.pivot(
        index="Corner",
        columns="Driver",
        values=metrics
    )

    comparison.columns = [
        f"{metric}_{driver}"
        for metric, driver in comparison.columns
    ]

    comparison = comparison.reset_index()

    for metric in metrics:

        ver_column = f"{metric}_VER"
        lec_column = f"{metric}_LEC"

        comparison[f"{metric}_VER_minus_LEC"] = (
            comparison[ver_column]
            - comparison[lec_column]
        )

    detailed_file = (
        OUTPUT_DIR / "corner_segment_times.csv"
    )

    comparison_file = (
        OUTPUT_DIR / "corner_segment_time_comparison.csv"
    )

    output.to_csv(
        detailed_file,
        index=False
    )

    comparison.to_csv(
        comparison_file,
        index=False
    )

    print("\n" + "=" * 85)
    print("CORNER SEGMENT TIME ANALYSIS COMPLETED")

    print("Driver records:", len(output))
    print("Corner events:", output["Corner"].nunique())

    print("\nVER minus LEC comparison:")
    print(
        comparison[
            [
                "Corner",
                "Start_to_apex_time_s_VER_minus_LEC",
                "Apex_to_50m_time_s_VER_minus_LEC",
                "Apex_to_100m_time_s_VER_minus_LEC",
                "Total_start_to_100m_time_s_VER_minus_LEC"
            ]
        ].to_string(index=False)
    )

    print("\nDetailed output:", detailed_file)
    print("Comparison output:", comparison_file)


if __name__ == "__main__":
    main()

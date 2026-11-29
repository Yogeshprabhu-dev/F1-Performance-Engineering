from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed" / "2024" /
    "features" / "lap_performance_features.parquet"
)

OUTPUT_DIR = ROOT / "reports" / "quality"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_COLUMNS = [
    "season", "round", "event", "session", "Driver", "Stint"
]

SECTOR_COLUMNS = [
    "Sector1Time", "Sector2Time", "Sector3Time"
]

MIN_NEIGHBOURS = 2
MIN_LAP_DEVIATION_SECONDS = 8.0
LAP_DEVIATION_RATIO = 0.08

MIN_SECTOR_DEVIATION_SECONDS = 4.0
SECTOR_DEVIATION_RATIO = 0.12


def to_seconds(series):
    """Convert numeric or timedelta-like values into seconds."""
    numeric = pd.to_numeric(series, errors="coerce")

    if numeric.notna().any():
        return numeric

    timedeltas = pd.to_timedelta(series, errors="coerce")
    return timedeltas.dt.total_seconds()


def as_bool(value):
    if pd.isna(value):
        return False

    if isinstance(value, str):
        return value.strip().lower() in {
            "true", "1", "yes", "y"
        }

    return bool(value)


def classify_stint(group):
    group = group.sort_values("LapNumber").copy()
    group = group.reset_index(drop=True)

    lap_times = pd.to_numeric(
        group["lap_time_seconds"], errors="coerce"
    ).to_numpy(dtype=float)

    sector_values = {}

    for column in SECTOR_COLUMNS:
        if column in group.columns:
            sector_values[column] = to_seconds(
                group[column]
            ).to_numpy(dtype=float)

    classifications = []
    reasons = []
    lap_deviations = []
    sector_flags = []

    for i in range(len(group)):
        current_lap = lap_times[i]

        flags = []
        deviation = np.nan

        # Compare the current lap with nearby laps,
        # excluding the current lap itself.
        neighbour_indices = list(
            range(max(0, i - 2), i)
        ) + list(
            range(i + 1, min(len(group), i + 3))
        )

        neighbour_times = [
            lap_times[j]
            for j in neighbour_indices
            if np.isfinite(lap_times[j]) and lap_times[j] > 0
        ]

        if (
            np.isfinite(current_lap)
            and current_lap > 0
            and len(neighbour_times) >= MIN_NEIGHBOURS
        ):
            local_baseline = float(
                np.median(neighbour_times)
            )

            deviation = current_lap - local_baseline

            threshold = max(
                MIN_LAP_DEVIATION_SECONDS,
                LAP_DEVIATION_RATIO * local_baseline
            )

            if deviation > threshold:
                flags.append("SLOW_LAP_VS_NEIGHBOURS")

        # Compare individual sectors against nearby laps.
        for column, values in sector_values.items():
            current_sector = values[i]

            neighbour_sectors = [
                values[j]
                for j in neighbour_indices
                if np.isfinite(values[j]) and values[j] > 0
            ]

            if (
                not np.isfinite(current_sector)
                or current_sector <= 0
                or len(neighbour_sectors) < MIN_NEIGHBOURS
            ):
                continue

            sector_baseline = float(
                np.median(neighbour_sectors)
            )

            sector_threshold = max(
                MIN_SECTOR_DEVIATION_SECONDS,
                SECTOR_DEVIATION_RATIO * sector_baseline
            )

            if current_sector - sector_baseline > sector_threshold:
                flags.append(
                    f"{column.upper()}_ANOMALY"
                )

        # Existing timing-quality flags.
        accurate = (
            as_bool(group.loc[i, "is_accurate_flag"])
            if "is_accurate_flag" in group.columns
            else True
        )

        deleted = (
            as_bool(group.loc[i, "is_deleted_flag"])
            if "is_deleted_flag" in group.columns
            else False
        )

        pit_lap = (
            as_bool(group.loc[i, "is_pit_entry_or_exit_lap"])
            if "is_pit_entry_or_exit_lap" in group.columns
            else False
        )

        if deleted:
            flags.append("DELETED_LAP_FLAG")

        if not accurate:
            flags.append("INACCURATE_LAP_FLAG")

        if pit_lap:
            flags.append("PIT_ENTRY_OR_EXIT_LAP")

        # Assign a transparent classification.
        timing_flags = [
            x for x in flags
            if x in {
                "DELETED_LAP_FLAG",
                "INACCURATE_LAP_FLAG"
            }
        ]

        pace_flags = [
            x for x in flags
            if x not in {
                "DELETED_LAP_FLAG",
                "INACCURATE_LAP_FLAG",
                "PIT_ENTRY_OR_EXIT_LAP"
            }
        ]

        if timing_flags:
            classification = "TIMING_FLAGGED"
        elif pit_lap:
            classification = "PIT_LAP_REVIEW"
        elif len(neighbour_times) < MIN_NEIGHBOURS:
            classification = "NOT_ASSESSED_SHORT_STINT"
        elif pace_flags:
            classification = "REVIEW_PACE_ANOMALY"
        else:
            classification = "STANDARD_CANDIDATE"

        classifications.append(classification)
        reasons.append(";".join(flags) if flags else "NONE")
        lap_deviations.append(deviation)
        sector_flags.append(len([
            x for x in flags if "ANOMALY" in x
        ]))

    group["lap_quality_class"] = classifications
    group["lap_quality_reason"] = reasons
    group["local_lap_deviation_seconds"] = lap_deviations
    group["sector_anomaly_count"] = sector_flags

    return group


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    print("Loading lap performance features...")
    df = pd.read_parquet(INPUT_FILE)

    required = [
        "Driver", "Stint", "LapNumber", "lap_time_seconds"
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    group_columns = [
        column for column in GROUP_COLUMNS
        if column in df.columns
    ]

    print(f"Input records: {len(df):,}")
    print(f"Grouping columns: {group_columns}")

    results = []

    for _, group in df.groupby(
        group_columns,
        dropna=False,
        sort=False
    ):
        results.append(classify_stint(group))

    output = pd.concat(results, ignore_index=True)

    csv_path = OUTPUT_DIR / "lap_quality_classification_2024.csv"
    parquet_path = OUTPUT_DIR / "lap_quality_classification_2024.parquet"
    summary_path = OUTPUT_DIR / "lap_quality_summary_2024.json"

    output.to_csv(csv_path, index=False)
    output.to_parquet(parquet_path, index=False)

    counts = (
        output["lap_quality_class"]
        .value_counts(dropna=False)
        .to_dict()
    )

    summary = {
        "season": 2024,
        "input_records": int(len(df)),
        "output_records": int(len(output)),
        "classification_counts": {
            str(key): int(value)
            for key, value in counts.items()
        },
        "thresholds": {
            "minimum_neighbours": MIN_NEIGHBOURS,
            "minimum_lap_deviation_seconds":
                MIN_LAP_DEVIATION_SECONDS,
            "lap_deviation_ratio": LAP_DEVIATION_RATIO,
            "minimum_sector_deviation_seconds":
                MIN_SECTOR_DEVIATION_SECONDS,
            "sector_deviation_ratio": SECTOR_DEVIATION_RATIO
        },
        "important_note": (
            "Pace anomalies are flagged for review. "
            "They are not automatically removed from the dataset."
        )
    }

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nClassification complete.")
    print("\nClassification counts:")
    print(output["lap_quality_class"].value_counts())

    print("\nFiles created:")
    print(csv_path)
    print(parquet_path)
    print(summary_path)


if __name__ == "__main__":
    main()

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

# V2 thresholds
BASELINE_QUANTILE = 0.35
MIN_VALID_STINT_LAPS = 4
MIN_SECTOR_BASELINE_LAPS = 3

MIN_LAP_DEVIATION_SECONDS = 8.0
LAP_DEVIATION_RATIO = 0.08

MIN_SECTOR_DEVIATION_SECONDS = 4.0
SECTOR_DEVIATION_RATIO = 0.12


def to_seconds(series):
    """Convert timedelta or numeric values to seconds."""
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds()

    numeric = pd.to_numeric(series, errors="coerce")

    if numeric.notna().any():
        return numeric

    return pd.to_timedelta(
        series, errors="coerce"
    ).dt.total_seconds()


def as_bool(value, default=False):
    if pd.isna(value):
        return default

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

    accurate = np.array([
        as_bool(x, default=True)
        for x in group.get(
            "is_accurate_flag",
            pd.Series(True, index=group.index)
        )
    ])

    deleted = np.array([
        as_bool(x)
        for x in group.get(
            "is_deleted_flag",
            pd.Series(False, index=group.index)
        )
    ])

    pit_lap = np.array([
        as_bool(x)
        for x in group.get(
            "is_pit_entry_or_exit_lap",
            pd.Series(False, index=group.index)
        )
    ])

    # Only clean, valid laps contribute to the baseline.
    clean_lap_mask = (
        np.isfinite(lap_times)
        & (lap_times > 0)
        & accurate
        & ~deleted
        & ~pit_lap
    )

    valid_lap_count = int(clean_lap_mask.sum())

    lap_baseline = np.nan

    if valid_lap_count >= MIN_VALID_STINT_LAPS:
        lap_baseline = float(
            np.quantile(
                lap_times[clean_lap_mask],
                BASELINE_QUANTILE
            )
        )

    # Calculate independent sector baselines.
    sector_baselines = {}

    for column, values in sector_values.items():
        valid_sector_mask = (
            clean_lap_mask
            & np.isfinite(values)
            & (values > 0)
        )

        if valid_sector_mask.sum() >= MIN_SECTOR_BASELINE_LAPS:
            sector_baselines[column] = float(
                np.quantile(
                    values[valid_sector_mask],
                    BASELINE_QUANTILE
                )
            )
        else:
            sector_baselines[column] = np.nan

    classifications = []
    confidence_levels = []
    reasons_list = []
    lap_deviations = []
    sector_counts = []

    for i in range(len(group)):
        flags = []
        current_lap = lap_times[i]

        lap_deviation = np.nan
        lap_anomaly = False

        if np.isfinite(lap_baseline) and np.isfinite(current_lap):
            lap_deviation = current_lap - lap_baseline

            lap_threshold = max(
                MIN_LAP_DEVIATION_SECONDS,
                LAP_DEVIATION_RATIO * lap_baseline
            )

            if lap_deviation > lap_threshold:
                lap_anomaly = True
                flags.append("SLOW_LAP_VS_STINT_BASELINE")

        sector_anomaly_count = 0

        for column, values in sector_values.items():
            current_sector = values[i]
            baseline = sector_baselines.get(column, np.nan)

            if (
                not np.isfinite(current_sector)
                or current_sector <= 0
                or not np.isfinite(baseline)
            ):
                continue

            threshold = max(
                MIN_SECTOR_DEVIATION_SECONDS,
                SECTOR_DEVIATION_RATIO * baseline
            )

            deviation = current_sector - baseline

            if deviation > threshold:
                sector_anomaly_count += 1
                flags.append(f"{column.upper()}_ANOMALY")

        if deleted[i]:
            flags.append("DELETED_LAP_FLAG")

        if not accurate[i]:
            flags.append("INACCURATE_LAP_FLAG")

        if pit_lap[i]:
            flags.append("PIT_ENTRY_OR_EXIT_LAP")

        timing_flag = deleted[i] or not accurate[i]

        if timing_flag:
            classification = "TIMING_FLAGGED"
            confidence = "HIGH"

        elif pit_lap[i]:
            classification = "PIT_LAP_REVIEW"
            confidence = "MEDIUM"

        elif valid_lap_count < MIN_VALID_STINT_LAPS:
            classification = "NOT_ASSESSED_SHORT_STINT"
            confidence = "NONE"

        elif lap_anomaly or sector_anomaly_count >= 2:
            classification = "REVIEW_PACE_ANOMALY"
            confidence = "HIGH"

        elif sector_anomaly_count == 1:
            classification = "REVIEW_SECTOR_ANOMALY"
            confidence = "MEDIUM"

        else:
            classification = "STANDARD_CANDIDATE"
            confidence = "NONE"

        classifications.append(classification)
        confidence_levels.append(confidence)
        reasons_list.append(
            ";".join(flags) if flags else "NONE"
        )
        lap_deviations.append(lap_deviation)
        sector_counts.append(sector_anomaly_count)

    group["stint_valid_lap_count"] = valid_lap_count
    group["stint_lap_baseline_seconds"] = lap_baseline
    group["lap_quality_class_v2"] = classifications
    group["lap_quality_confidence_v2"] = confidence_levels
    group["lap_quality_reason_v2"] = reasons_list
    group["stint_lap_deviation_seconds_v2"] = lap_deviations
    group["sector_anomaly_count_v2"] = sector_counts

    return group


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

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
        raise ValueError(f"Missing columns: {missing}")

    group_columns = [
        column for column in GROUP_COLUMNS
        if column in df.columns
    ]

    print(f"Input records: {len(df):,}")
    print(f"Grouping columns: {group_columns}")
    print(f"Baseline quantile: {BASELINE_QUANTILE}")

    results = []

    for _, group in df.groupby(
        group_columns,
        dropna=False,
        sort=False
    ):
        results.append(classify_stint(group))

    output = pd.concat(results, ignore_index=True)

    csv_path = OUTPUT_DIR / "lap_quality_classification_2024_v2.csv"
    parquet_path = OUTPUT_DIR / "lap_quality_classification_2024_v2.parquet"
    summary_path = OUTPUT_DIR / "lap_quality_summary_2024_v2.json"

    output.to_csv(csv_path, index=False)
    output.to_parquet(parquet_path, index=False)

    counts = (
        output["lap_quality_class_v2"]
        .value_counts(dropna=False)
        .to_dict()
    )

    summary = {
        "season": 2024,
        "version": "V2",
        "input_records": int(len(df)),
        "output_records": int(len(output)),
        "classification_counts": {
            str(key): int(value)
            for key, value in counts.items()
        },
        "confidence_counts": {
            str(key): int(value)
            for key, value in output[
                "lap_quality_confidence_v2"
            ].value_counts().to_dict().items()
        },
        "thresholds": {
            "baseline_quantile": BASELINE_QUANTILE,
            "minimum_valid_stint_laps": MIN_VALID_STINT_LAPS,
            "minimum_sector_baseline_laps":
                MIN_SECTOR_BASELINE_LAPS,
            "minimum_lap_deviation_seconds":
                MIN_LAP_DEVIATION_SECONDS,
            "lap_deviation_ratio": LAP_DEVIATION_RATIO,
            "minimum_sector_deviation_seconds":
                MIN_SECTOR_DEVIATION_SECONDS,
            "sector_deviation_ratio": SECTOR_DEVIATION_RATIO
        },
        "important_note": (
            "Anomalies are flagged for review, not automatically removed."
        )
    }

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nV2 classification complete.")
    print("\nClassification counts:")
    print(output["lap_quality_class_v2"].value_counts())

    print("\nConfidence counts:")
    print(output["lap_quality_confidence_v2"].value_counts())

    print("\nOutput files:")
    print(csv_path)
    print(parquet_path)
    print(summary_path)


if __name__ == "__main__":
    main()

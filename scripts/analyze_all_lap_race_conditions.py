
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "data/processed/2024/race_context/"
    / "2024_R21_R_all_lap_context.csv"
)

OUTPUT_DIR = ROOT / "reports/analysis"

OUTPUT_FILE = (
    OUTPUT_DIR / "2024_R21_all_lap_sector_conditions.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "2024_R21_all_lap_sector_conditions_summary.csv"
)

VALIDATION_FILE = (
    OUTPUT_DIR / "2024_R21_all_lap_sector_conditions_validation.txt"
)

SECTORS = {
    "S1": {
        "start": "LapStartTime_UTC",
        "end": "Sector1SessionTime_UTC_effective",
    },
    "S2": {
        "start": "Sector1SessionTime_UTC_effective",
        "end": "Sector2SessionTime_UTC",
    },
    "S3": {
        "start": "Sector2SessionTime_UTC",
        "end": "Sector3SessionTime_UTC",
    },
}

STATUS_CODES = [1, 2, 4, 5, 6, 7]

STATUS_NAMES = {
    1: "clear",
    2: "yellow",
    4: "safety_car",
    5: "red_flag",
    6: "vsc_deployed",
    7: "vsc_ending",
}


def parse_bool(value):
    """Safely parse booleans from CSV values."""
    if pd.isna(value):
        return False

    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in {
        "true", "1", "yes", "y"
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    laps = pd.read_csv(INPUT_FILE)

    required_columns = [
        "Driver",
        "LapNumber",
        "standard_lap_eligible",
        "LapStartTime_UTC",
        "Sector1SessionTime_UTC_effective",
        "Sector2SessionTime_UTC",
        "Sector3SessionTime_UTC",
    ]

    for sector in SECTORS:
        required_columns.extend([
            f"{sector}_context_available",
            f"{sector}_after_race",
            f"{sector}_clipped_at_chequered",
        ])

        for code in STATUS_CODES:
            required_columns.append(
                f"{sector}_status_{code}_seconds"
            )

    missing = [
        column for column in required_columns
        if column not in laps.columns
    ]

    if missing:
        raise ValueError(
            "Required columns are missing:\n"
            + "\n".join(missing)
        )

    # Parse all sector boundaries as UTC timestamps.
    time_columns = {
        "LapStartTime_UTC",
        "Sector1SessionTime_UTC_effective",
        "Sector2SessionTime_UTC",
        "Sector3SessionTime_UTC",
    }

    for column in time_columns:
        laps[column] = pd.to_datetime(
            laps[column],
            errors="coerce",
            utc=True,
        )

    records = []

    for _, lap in laps.iterrows():
        for sector, boundaries in SECTORS.items():

            start_time = lap[boundaries["start"]]
            end_time = lap[boundaries["end"]]

            if pd.notna(start_time) and pd.notna(end_time):
                duration = (
                    end_time - start_time
                ).total_seconds()
            else:
                duration = None

            context_available = parse_bool(
                lap[f"{sector}_context_available"]
            )

            after_race = parse_bool(
                lap[f"{sector}_after_race"]
            )

            clipped = parse_bool(
                lap[f"{sector}_clipped_at_chequered"]
            )

            status_values = {}

            for code in STATUS_CODES:
                column = f"{sector}_status_{code}_seconds"

                value = pd.to_numeric(
                    pd.Series([lap[column]]),
                    errors="coerce",
                ).iloc[0]

                status_values[code] = value

            status_complete = all(
                pd.notna(status_values[code])
                for code in STATUS_CODES
            )

            status_sum = (
                sum(status_values.values())
                if status_complete
                else None
            )

            has_yellow = (
                pd.notna(status_values[2])
                and status_values[2] > 0
            )

            has_safety_car = (
                pd.notna(status_values[4])
                and status_values[4] > 0
            )

            has_red_flag = (
                pd.notna(status_values[5])
                and status_values[5] > 0
            )

            has_vsc = any(
                pd.notna(status_values[code])
                and status_values[code] > 0
                for code in [6, 7]
            )

            interruption_types = []

            if has_yellow:
                interruption_types.append("YELLOW")

            if has_safety_car:
                interruption_types.append("SAFETY_CAR")

            if has_red_flag:
                interruption_types.append("RED_FLAG")

            if has_vsc:
                interruption_types.append("VSC")

            if not interruption_types:
                interruption_label = "NONE"
            else:
                interruption_label = "+".join(
                    interruption_types
                )

            strict_eligible = (
                context_available
                and status_complete
                and not after_race
                and not clipped
                and pd.notna(duration)
                and duration > 0
            )

            record = {
                "Driver": lap["Driver"],
                "LapNumber": lap["LapNumber"],
                "sector": sector,
                "standard_lap_eligible": parse_bool(
                    lap["standard_lap_eligible"]
                ),
                "sector_start_utc": start_time,
                "sector_end_utc": end_time,
                "sector_duration_seconds": duration,
                "context_available": context_available,
                "context_status_complete": status_complete,
                "after_race": after_race,
                "clipped_at_chequered": clipped,
                "status_duration_sum_seconds": status_sum,
                "has_yellow": has_yellow,
                "has_safety_car": has_safety_car,
                "has_red_flag": has_red_flag,
                "has_vsc": has_vsc,
                "interruption_types": interruption_label,
                "strict_eligible": strict_eligible,
            }

            for code in STATUS_CODES:
                record[
                    f"status_{code}_seconds"
                ] = status_values[code]

            records.append(record)

    result = pd.DataFrame(records)

    # Calculate status exposure percentages where valid.
    for code in STATUS_CODES:
        seconds_column = f"status_{code}_seconds"

        result[
            f"status_{code}_exposure_pct"
        ] = (
            result[seconds_column]
            / result["sector_duration_seconds"]
            * 100
        )

    # Build sector-level summary without dropping any records.
    summary_rows = []

    for sector in ["S1", "S2", "S3"]:
        subset = result[result["sector"] == sector]

        summary_rows.append({
            "sector": sector,
            "records": len(subset),
            "context_available": int(
                subset["context_available"].sum()
            ),
            "context_status_complete": int(
                subset["context_status_complete"].sum()
            ),
            "yellow_exposed": int(
                subset["has_yellow"].sum()
            ),
            "safety_car_exposed": int(
                subset["has_safety_car"].sum()
            ),
            "red_flag_exposed": int(
                subset["has_red_flag"].sum()
            ),
            "vsc_exposed": int(
                subset["has_vsc"].sum()
            ),
            "after_race": int(
                subset["after_race"].sum()
            ),
            "clipped_at_chequered": int(
                subset["clipped_at_chequered"].sum()
            ),
            "strict_eligible": int(
                subset["strict_eligible"].sum()
            ),
            "unique_drivers": subset["Driver"].nunique(),
        })

    summary = pd.DataFrame(summary_rows)

    # Validation checks.
    expected_rows = len(laps) * 3
    duplicate_keys = int(
        result.duplicated(
            ["Driver", "LapNumber", "sector"]
        ).sum()
    )

    status_mismatch = (
        result[
            result["context_status_complete"]
            & result["sector_duration_seconds"].notna()
        ]
        .assign(
            difference=lambda df: (
                df["status_duration_sum_seconds"]
                - df["sector_duration_seconds"]
            ).abs()
        )
    )

    mismatch_over_1s = int(
        (status_mismatch["difference"] > 1.0).sum()
    )

    validation_lines = [
        "SÃO PAULO 2024 ALL-LAP SECTOR CONDITIONS VALIDATION",
        "=" * 65,
        f"Original lap records: {len(laps)}",
        f"Expected sector records: {expected_rows}",
        f"Generated sector records: {len(result)}",
        f"Duplicate Driver/LapNumber/Sector keys: {duplicate_keys}",
        f"Status-duration mismatches over 1 second: {mismatch_over_1s}",
        "",
        "SECTOR SUMMARY",
        summary.to_string(index=False),
        "",
        "INTERRUPTION TYPE COUNTS",
        result["interruption_types"].value_counts(
            dropna=False
        ).to_string(),
        "",
        "CONTEXT AVAILABILITY",
        result["context_available"].value_counts(
            dropna=False
        ).to_string(),
        "",
    ]

    checks = {
        "row_count_correct": len(result) == expected_rows,
        "no_duplicate_keys": duplicate_keys == 0,
        "all_original_laps_represented": (
            result[["Driver", "LapNumber"]]
            .drop_duplicates()
            .shape[0]
            == laps[["Driver", "LapNumber"]]
            .drop_duplicates()
            .shape[0]
        ),
        "no_negative_sector_durations": not (
            result["sector_duration_seconds"].dropna() < 0
        ).any(),
    }

    validation_lines.extend([
        "VALIDATION CHECKS",
        "-" * 65,
    ])

    for name, passed in checks.items():
        validation_lines.append(
            f"{name}: {'PASS' if passed else 'FAIL'}"
        )

    overall_pass = all(checks.values())

    validation_lines.extend([
        "",
        f"OVERALL: {'PASS' if overall_pass else 'FAIL'}",
    ])

    # Write new files only. Existing datasets are not modified.
    result.to_csv(OUTPUT_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)

    VALIDATION_FILE.write_text(
        "\n".join(validation_lines),
        encoding="utf-8",
    )

    print("\n".join(validation_lines))

    print("\nOUTPUT FILES")
    print(OUTPUT_FILE)
    print(SUMMARY_FILE)
    print(VALIDATION_FILE)

    if not overall_pass:
        raise RuntimeError(
            "Validation failed. Inspect the validation report."
        )


if __name__ == "__main__":
    main()

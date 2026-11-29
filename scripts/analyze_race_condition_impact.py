
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "data/processed/2024/features/"
    "lap_performance_features_with_race_context.csv"
)

OUTPUT_DIR = ROOT / "reports/analysis"

STATUS_CODES = [1, 2, 4, 5, 6, 7]

STATUS_NAMES = {
    1: "GREEN_CLEAR",
    2: "YELLOW",
    4: "SAFETY_CAR",
    5: "RED_FLAG",
    6: "VSC_DEPLOYED",
    7: "VSC_ENDING",
}

SECTORS = {
    "S1": "sector1time_seconds",
    "S2": "sector2time_seconds",
    "S3": "sector3time_seconds",
}


def main():
    print("Loading enriched feature dataset...")

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(INPUT, low_memory=False)

    required = [
        "season", "round", "session", "Driver",
        "LapNumber", "race_context_enriched",
    ]

    for sector in SECTORS:
        required.extend([
            f"{sector}_context_available",
            f"{sector}_duration_seconds",
            f"{sector}_after_race",
            f"{sector}_clipped_at_chequered",
        ])

        required.extend(
            f"{sector}_status_{code}_seconds"
            for code in STATUS_CODES
        )

    required.extend(SECTORS.values())

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Select only São Paulo 2024 race records.
    race = df[
        df["race_context_enriched"].eq(True)
        & df["season"].eq(2024)
        & df["round"].eq(21)
        & df["session"].eq("R")
    ].copy()

    print("Enriched race records:", len(race))

    if len(race) != 943:
        raise ValueError(
            f"Expected 943 enriched records, found {len(race)}"
        )

    exposure_rows = []
    sector_rows = []

    for sector, sector_time_col in SECTORS.items():

        for _, row in race.iterrows():

            available = row[f"{sector}_context_available"]

            if pd.isna(available) or not bool(available):
                continue

            duration = row[f"{sector}_duration_seconds"]

            if pd.isna(duration) or duration <= 0:
                continue

            status_values = {
                code: row[f"{sector}_status_{code}_seconds"]
                for code in STATUS_CODES
            }

            status_values = {
                code: float(value) if pd.notna(value) else 0.0
                for code, value in status_values.items()
            }

            total_exposure = sum(status_values.values())

            if total_exposure <= 0:
                continue

            # Validate that exposure accounts for sector duration.
            if abs(total_exposure - duration) > 0.02:
                raise ValueError(
                    f"Exposure mismatch: {row['Driver']} "
                    f"Lap {row['LapNumber']} {sector}"
                )

            sector_time = row[sector_time_col]

            clipped = bool(
                row[f"{sector}_clipped_at_chequered"]
            )

            after_race = bool(
                row[f"{sector}_after_race"]
            )

            positive_statuses = [
                code for code, seconds in status_values.items()
                if seconds > 0.001
            ]

            if positive_statuses == [1]:
                condition = "CLEAR_ONLY"
            elif 2 in positive_statuses:
                condition = "YELLOW_EXPOSED"
            elif any(code in positive_statuses for code in [4, 5, 6, 7]):
                condition = "SC_VSC_OR_RED_EXPOSED"
            else:
                condition = "MIXED_OR_OTHER"

            # Do not use clipped or after-race sectors for
            # complete-sector performance comparisons.
            complete_sector = (
                pd.notna(sector_time)
                and not clipped
                and not after_race
                and abs(float(sector_time) - duration) <= 0.25
            )

            record = {
                "season": row["season"],
                "round": row["round"],
                "session": row["session"],
                "Driver": row["Driver"],
                "LapNumber": row["LapNumber"],
                "sector": sector,
                "sector_time_seconds": sector_time,
                "context_duration_seconds": duration,
                "condition_group": condition,
                "complete_sector": complete_sector,
                "clipped_at_chequered": clipped,
                "after_race": after_race,
            }

            for code, seconds in status_values.items():
                record[f"status_{code}_seconds"] = seconds

                record[f"status_{code}_percentage"] = (
                    seconds / total_exposure * 100
                )

            sector_rows.append(record)

            for code, seconds in status_values.items():
                if seconds > 0:
                    exposure_rows.append({
                        "sector": sector,
                        "status_code": code,
                        "status_name": STATUS_NAMES[code],
                        "exposure_seconds": seconds,
                        "driver": row["Driver"],
                        "lap_number": row["LapNumber"],
                    })

    sectors_df = pd.DataFrame(sector_rows)
    exposure_df = pd.DataFrame(exposure_rows)

    if sectors_df.empty:
        raise RuntimeError("No valid sector exposure records found.")

    # Total exposure by sector and track status.
    exposure_summary = (
        exposure_df.groupby(
            ["sector", "status_code", "status_name"],
            as_index=False
        )
        .agg(
            total_exposure_seconds=("exposure_seconds", "sum"),
            exposure_occurrences=("exposure_seconds", "size"),
            drivers_affected=("driver", "nunique"),
        )
    )

    # Sector condition sample sizes.
    condition_summary = (
        sectors_df.groupby(
            ["sector", "condition_group"],
            as_index=False
        )
        .agg(
            sector_records=("condition_group", "size"),
            complete_sector_records=("complete_sector", "sum"),
            mean_sector_time_seconds=("sector_time_seconds", "mean"),
            median_sector_time_seconds=("sector_time_seconds", "median"),
        )
    )

    # Separate complete-sector sample counts.
    complete_condition_summary = (
        sectors_df[sectors_df["complete_sector"]]
        .groupby(
            ["sector", "condition_group"],
            as_index=False
        )
        .agg(
            complete_sector_count=("sector_time_seconds", "count"),
            mean_sector_time_seconds=("sector_time_seconds", "mean"),
            median_sector_time_seconds=("sector_time_seconds", "median"),
        )
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sectors_df.to_csv(
        OUTPUT_DIR / "2024_R21_sector_condition_records.csv",
        index=False
    )

    exposure_summary.to_csv(
        OUTPUT_DIR / "2024_R21_track_status_exposure_summary.csv",
        index=False
    )

    condition_summary.to_csv(
        OUTPUT_DIR / "2024_R21_sector_condition_summary.csv",
        index=False
    )

    complete_condition_summary.to_csv(
        OUTPUT_DIR / "2024_R21_complete_sector_performance_summary.csv",
        index=False
    )

    print("\nSECTOR EXPOSURE SUMMARY")
    print(exposure_summary.to_string(index=False))

    print("\nSECTOR CONDITION SUMMARY")
    print(condition_summary.to_string(index=False))

    print("\nCOMPLETE SECTOR PERFORMANCE SAMPLE")
    print(complete_condition_summary.to_string(index=False))

    print("\nEXCLUDED FROM COMPLETE-SECTOR COMPARISON")
    print("Clipped sectors:", int(sectors_df["clipped_at_chequered"].sum()))
    print("After-race sectors:", int(sectors_df["after_race"].sum()))
    print("Incomplete sectors:", int((~sectors_df["complete_sector"]).sum()))

    print("\nANALYSIS COMPLETED")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

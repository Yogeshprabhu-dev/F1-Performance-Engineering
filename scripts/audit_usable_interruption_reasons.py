
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SECTOR_FILE = (
    ROOT / "reports/analysis/"
    / "2024_R21_all_lap_sector_conditions.csv"
)

LAP_FILE = (
    ROOT / "data/processed/2024/race_context/"
    / "2024_R21_R_all_lap_context.csv"
)

OUTPUT = (
    ROOT / "reports/analysis/"
    / "2024_R21_usable_interruption_reasons.csv"
)

SUMMARY_OUTPUT = (
    ROOT / "reports/analysis/"
    / "2024_R21_usable_interruption_summary.csv"
)


def to_bool(series):
    return series.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes"]
    )


sectors = pd.read_csv(SECTOR_FILE)
laps = pd.read_csv(LAP_FILE)

reason_columns = [
    "Driver",
    "LapNumber",
    "standard_lap_eligible",
    "is_accurate_flag",
    "is_deleted_flag",
    "is_pit_entry_or_exit_lap",
    "lap_time_available",
]

reasons = laps[reason_columns].copy()

for column in reason_columns[2:]:
    reasons[column] = to_bool(reasons[column])


def exclusion_reason(row):
    result = []

    if not row["is_accurate_flag"]:
        result.append("INACCURATE")

    if row["is_deleted_flag"]:
        result.append("DELETED")

    if row["is_pit_entry_or_exit_lap"]:
        result.append("PIT_ENTRY_EXIT")

    if not row["lap_time_available"]:
        result.append("MISSING_LAP_TIME")

    return "+".join(result) if result else "OTHER"


reasons["exclusion_reason"] = reasons.apply(
    exclusion_reason, axis=1
)

df = sectors.merge(
    reasons[
        [
            "Driver",
            "LapNumber",
            "exclusion_reason",
        ]
    ],
    on=["Driver", "LapNumber"],
    how="left",
    validate="many_to_one",
)

for column in [
    "context_available",
    "context_status_complete",
    "after_race",
    "clipped_at_chequered",
    "has_yellow",
    "has_safety_car",
    "has_red_flag",
    "has_vsc",
]:
    df[column] = to_bool(df[column])

df["sector_duration_seconds"] = pd.to_numeric(
    df["sector_duration_seconds"],
    errors="coerce",
)

# Retain only usable non-standard sectors.
usable = df[
    ~df["standard_lap_eligible"]
    & df["context_available"]
    & df["context_status_complete"]
    & ~df["after_race"]
    & ~df["clipped_at_chequered"]
    & df["sector_duration_seconds"].gt(0)
].copy()

print("\nUSABLE NON-STANDARD SECTORS:", len(usable))

conditions = [
    "has_yellow",
    "has_safety_car",
    "has_red_flag",
    "has_vsc",
]

summary = (
    usable.groupby("exclusion_reason")
    .agg(
        sector_records=("sector", "size"),
        unique_drivers=("Driver", "nunique"),
    )
    .reset_index()
)

for condition in conditions:
    counts = (
        usable.groupby("exclusion_reason")[condition]
        .sum()
        .rename(condition)
        .reset_index()
    )

    summary = summary.merge(
        counts,
        on="exclusion_reason",
        how="left",
    )

print("\nEXPOSURE BY EXCLUSION REASON")
print(summary.to_string(index=False))

print("\nEXPOSURE BY SECTOR")
sector_summary = (
    usable.groupby("sector")
    .agg(
        records=("sector", "size"),
        yellow=("has_yellow", "sum"),
        safety_car=("has_safety_car", "sum"),
        red_flag=("has_red_flag", "sum"),
        vsc=("has_vsc", "sum"),
    )
    .reset_index()
)

print(sector_summary.to_string(index=False))

summary.to_csv(SUMMARY_OUTPUT, index=False)
usable.to_csv(OUTPUT, index=False)

print("\nSAVED:")
print(OUTPUT)
print(SUMMARY_OUTPUT)

if len(usable) != 500:
    print(
        "\nWARNING: Expected 500 usable non-standard sectors. "
        "Investigate the difference."
    )
else:
    print("\nUSABLE SECTOR COUNT VALIDATION: PASS")

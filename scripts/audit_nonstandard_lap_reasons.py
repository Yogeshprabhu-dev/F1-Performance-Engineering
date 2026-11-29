
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ALL_LAPS = (
    ROOT / "data/processed/2024/race_context/"
    / "2024_R21_R_all_lap_context.csv"
)

SECTORS = (
    ROOT / "reports/analysis/"
    / "2024_R21_all_lap_sector_conditions.csv"
)

OUTPUT = (
    ROOT / "reports/analysis/"
    / "2024_R21_nonstandard_exclusion_reasons.csv"
)

laps = pd.read_csv(ALL_LAPS)
sectors = pd.read_csv(SECTORS)

# Recover original lap-level exclusion information.
required = [
    "Driver",
    "LapNumber",
    "standard_lap_eligible",
    "is_accurate_flag",
    "is_deleted_flag",
    "is_pit_entry_or_exit_lap",
    "lap_time_available",
]

missing = [c for c in required if c not in laps.columns]

if missing:
    raise ValueError(
        "Missing original exclusion columns: "
        + ", ".join(missing)
    )


def to_bool(series):
    return series.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes"]
    )


for column in [
    "standard_lap_eligible",
    "is_accurate_flag",
    "is_deleted_flag",
    "is_pit_entry_or_exit_lap",
    "lap_time_available",
]:
    laps[column] = to_bool(laps[column])

# Select the original non-standard laps.
nonstandard = laps[
    ~laps["standard_lap_eligible"]
].copy()

# Verify lap-level uniqueness.
if nonstandard.duplicated(["Driver", "LapNumber"]).any():
    raise ValueError("Duplicate original lap keys found.")

# Attach sector exposure information.
nonstandard_sectors = sectors.merge(
    nonstandard[required],
    on=["Driver", "LapNumber"],
    how="inner",
    suffixes=("", "_original"),
    validate="many_to_one",
)

print("\nORIGINAL NON-STANDARD LAP COUNT")
print(nonstandard[["Driver", "LapNumber"]].shape[0])

print("\nEXCLUSION REASON COUNTS")
print("----------------------")

reason_columns = {
    "INACCURATE": ~nonstandard["is_accurate_flag"],
    "DELETED": nonstandard["is_deleted_flag"],
    "PIT_ENTRY_EXIT": nonstandard["is_pit_entry_or_exit_lap"],
    "MISSING_LAP_TIME": ~nonstandard["lap_time_available"],
}

for reason, condition in reason_columns.items():
    print(f"{reason}: {int(condition.sum())}")

print("\nEXCLUSION REASON COMBINATIONS")
print("-----------------------------")

def reason_label(row):
    reasons = []

    if not row["is_accurate_flag"]:
        reasons.append("INACCURATE")

    if row["is_deleted_flag"]:
        reasons.append("DELETED")

    if row["is_pit_entry_or_exit_lap"]:
        reasons.append("PIT_ENTRY_EXIT")

    if not row["lap_time_available"]:
        reasons.append("MISSING_LAP_TIME")

    return "+".join(reasons) if reasons else "OTHER"

nonstandard["exclusion_reason"] = nonstandard.apply(
    reason_label, axis=1
)

print(
    nonstandard["exclusion_reason"]
    .value_counts(dropna=False)
    .to_string()
)

# Join reason labels to sector exposure records.
nonstandard_sectors = nonstandard_sectors.merge(
    nonstandard[
        ["Driver", "LapNumber", "exclusion_reason"]
    ],
    on=["Driver", "LapNumber"],
    how="left",
    validate="many_to_one",
)

print("\nINTERRUPTION EXPOSURE BY EXCLUSION REASON")
print("-----------------------------------------")

for column in [
    "has_yellow",
    "has_safety_car",
    "has_red_flag",
    "has_vsc",
]:
    nonstandard_sectors[column] = to_bool(
        nonstandard_sectors[column]
    )

summary = (
    nonstandard_sectors
    .groupby("exclusion_reason")
    .agg(
        sector_records=("sector", "size"),
        unique_drivers=("Driver", "nunique"),
        yellow_exposed=("has_yellow", "sum"),
        safety_car_exposed=("has_safety_car", "sum"),
        red_flag_exposed=("has_red_flag", "sum"),
        vsc_exposed=("has_vsc", "sum"),
    )
    .reset_index()
)

print(summary.to_string(index=False))

summary.to_csv(OUTPUT, index=False)

print("\nSaved:", OUTPUT)

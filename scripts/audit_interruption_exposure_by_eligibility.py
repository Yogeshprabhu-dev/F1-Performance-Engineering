
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "reports/analysis/"
    / "2024_R21_all_lap_sector_conditions.csv"
)

OUTPUT = (
    ROOT / "reports/analysis/"
    / "2024_R21_interruption_exposure_by_eligibility.csv"
)


def to_bool(series):
    return series.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes"]
    )


df = pd.read_csv(INPUT)

bool_columns = [
    "standard_lap_eligible",
    "context_available",
    "context_status_complete",
    "after_race",
    "clipped_at_chequered",
    "has_yellow",
    "has_safety_car",
    "has_red_flag",
    "has_vsc",
]

for column in bool_columns:
    df[column] = to_bool(df[column])

df["sector_duration_seconds"] = pd.to_numeric(
    df["sector_duration_seconds"],
    errors="coerce",
)

# Include usable sectors regardless of standard-lap eligibility.
df["usable_context"] = (
    df["context_available"]
    & df["context_status_complete"]
    & ~df["after_race"]
    & ~df["clipped_at_chequered"]
    & df["sector_duration_seconds"].notna()
    & (df["sector_duration_seconds"] > 0)
)

usable = df[df["usable_context"]].copy()

print("\nPOPULATION COUNTS")
print("-----------------")
print("All sector records:", len(df))
print("Usable context, all lap types:", len(usable))
print(
    "Standard eligible:",
    int(usable["standard_lap_eligible"].sum())
)
print(
    "Non-standard eligible:",
    int((~usable["standard_lap_eligible"]).sum())
)

print("\nEXPOSURE BY ELIGIBILITY")
print("----------------------")

exposure_columns = [
    "has_yellow",
    "has_safety_car",
    "has_red_flag",
    "has_vsc",
]

rows = []

for eligibility, group in usable.groupby(
    "standard_lap_eligible"
):
    label = (
        "STANDARD_ELIGIBLE"
        if eligibility
        else "NON_STANDARD_ELIGIBLE"
    )

    row = {
        "population": label,
        "records": len(group),
        "unique_drivers": group["Driver"].nunique(),
    }

    for column in exposure_columns:
        row[column] = int(group[column].sum())

    rows.append(row)

summary = pd.DataFrame(rows)

print(summary.to_string(index=False))

print("\nEXPOSURE BY SECTOR AND ELIGIBILITY")
print("----------------------------------")

sector_rows = []

for (eligibility, sector), group in usable.groupby(
    ["standard_lap_eligible", "sector"]
):
    sector_rows.append({
        "population": (
            "STANDARD_ELIGIBLE"
            if eligibility
            else "NON_STANDARD_ELIGIBLE"
        ),
        "sector": sector,
        "records": len(group),
        "yellow": int(group["has_yellow"].sum()),
        "safety_car": int(group["has_safety_car"].sum()),
        "red_flag": int(group["has_red_flag"].sum()),
        "vsc": int(group["has_vsc"].sum()),
    })

sector_summary = pd.DataFrame(sector_rows)

print(sector_summary.to_string(index=False))

print("\nNON-STANDARD INTERRUPTION RECORDS")
print("---------------------------------")

nonstandard_interrupted = usable[
    ~usable["standard_lap_eligible"]
    & (
        usable["has_safety_car"]
        | usable["has_red_flag"]
        | usable["has_vsc"]
    )
]

display_columns = [
    "Driver",
    "LapNumber",
    "sector",
    "interruption_types",
    "sector_duration_seconds",
    "standard_lap_eligible",
    "has_safety_car",
    "has_red_flag",
    "has_vsc",
]

if nonstandard_interrupted.empty:
    print("No non-standard SC, red-flag or VSC records found.")
else:
    print(
        nonstandard_interrupted[display_columns]
        .sort_values(["LapNumber", "sector", "Driver"])
        .to_string(index=False)
    )

# Save both population-level and sector-level results.
summary.to_csv(OUTPUT, index=False)

sector_output = (
    ROOT / "reports/analysis/"
    / "2024_R21_interruption_exposure_by_sector.csv"
)

sector_summary.to_csv(sector_output, index=False)

print("\nSAVED:")
print(OUTPUT)
print(sector_output)

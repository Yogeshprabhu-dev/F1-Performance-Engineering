
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "reports/analysis/"
    / "2024_R21_all_lap_sector_conditions.csv"
)

OUTPUT = (
    ROOT / "reports/analysis/"
    / "2024_R21_sector_duration_mismatches.csv"
)

df = pd.read_csv(INPUT)

df["duration_difference_seconds"] = (
    df["status_duration_sum_seconds"]
    - df["sector_duration_seconds"]
).abs()

mismatches = df[
    df["context_status_complete"]
    & df["sector_duration_seconds"].notna()
    & (df["duration_difference_seconds"] > 1.0)
].copy()

columns = [
    "Driver",
    "LapNumber",
    "sector",
    "standard_lap_eligible",
    "sector_start_utc",
    "sector_end_utc",
    "sector_duration_seconds",
    "status_duration_sum_seconds",
    "duration_difference_seconds",
    "context_available",
    "after_race",
    "clipped_at_chequered",
    "status_1_seconds",
    "status_2_seconds",
    "status_4_seconds",
    "status_5_seconds",
    "status_6_seconds",
    "status_7_seconds",
]

mismatches = mismatches[columns].sort_values(
    ["sector", "duration_difference_seconds"],
    ascending=[True, False],
)

print("\nMISMATCH COUNT:", len(mismatches))
print("\nMISMATCH DETAILS:\n")
print(mismatches.to_string(index=False))

mismatches.to_csv(OUTPUT, index=False)

print("\nSaved:", OUTPUT)

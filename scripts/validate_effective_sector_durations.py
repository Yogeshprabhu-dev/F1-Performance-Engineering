
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "reports/analysis/"
    / "2024_R21_all_lap_sector_conditions.csv"
)

OUTPUT = (
    ROOT / "reports/analysis/"
    / "2024_R21_effective_duration_validation.csv"
)

df = pd.read_csv(INPUT)

df["difference_seconds"] = (
    df["status_duration_sum_seconds"]
    - df["sector_duration_seconds"]
).abs()

valid = df[
    df["context_status_complete"]
    & df["sector_duration_seconds"].notna()
].copy()

non_clipped = valid[
    ~valid["clipped_at_chequered"].astype(bool)
    & ~valid["after_race"].astype(bool)
]

clipped = valid[
    valid["clipped_at_chequered"].astype(bool)
]

print("TOTAL VALID CONTEXT:", len(valid))
print("NON-CLIPPED SECTORS:", len(non_clipped))
print("CLIPPED SECTORS:", len(clipped))

print(
    "\nNON-CLIPPED DIFFERENCES OVER 1 SECOND:",
    int((non_clipped["difference_seconds"] > 1).sum())
)

print(
    "CLIPPED DIFFERENCES OVER 1 SECOND:",
    int((clipped["difference_seconds"] > 1).sum())
)

print("\nNON-CLIPPED DIFFERENCE SUMMARY:")
print(non_clipped["difference_seconds"].describe())

print("\nCLIPPED RECORDS:")
print(
    clipped[
        [
            "Driver",
            "LapNumber",
            "sector",
            "sector_duration_seconds",
            "status_duration_sum_seconds",
            "difference_seconds",
        ]
    ].to_string(index=False)
)

non_clipped.to_csv(OUTPUT, index=False)

print("\nSaved:", OUTPUT)

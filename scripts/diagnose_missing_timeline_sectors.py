
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FILE = (
    ROOT / "reports/analysis/"
    / "2024_R21_all_lap_sector_conditions.csv"
)

df = pd.read_csv(FILE)

bool_cols = [
    "standard_lap_eligible",
    "context_available",
    "context_status_complete",
    "after_race",
    "clipped_at_chequered",
]

for col in bool_cols:
    df[col] = (
        df[col].astype(str).str.strip().str.lower()
        .isin(["true", "1", "yes"])
    )

df["sector_start_utc"] = pd.to_datetime(
    df["sector_start_utc"], utc=True, errors="coerce"
)
df["sector_end_utc"] = pd.to_datetime(
    df["sector_end_utc"], utc=True, errors="coerce"
)
df["sector_duration_seconds"] = pd.to_numeric(
    df["sector_duration_seconds"], errors="coerce"
)

base = (
    ~df["standard_lap_eligible"]
    & df["context_available"]
    & df["context_status_complete"]
    & ~df["after_race"]
    & ~df["clipped_at_chequered"]
    & df["sector_duration_seconds"].gt(0)
)

print("BASE USABLE COUNT:", base.sum())

missing_timestamps = df[
    base
    & (
        df["sector_start_utc"].isna()
        | df["sector_end_utc"].isna()
    )
].copy()

print("\nMISSING TIMESTAMP RECORDS:", len(missing_timestamps))

if len(missing_timestamps):
    print(
        missing_timestamps[
            [
                "Driver",
                "LapNumber",
                "sector",
                "sector_start_utc",
                "sector_end_utc",
                "sector_duration_seconds",
                "interruption_types",
            ]
        ].to_string(index=False)
    )

print("\nTIMESTAMP COUNTS")
print("Missing starts:", df.loc[base, "sector_start_utc"].isna().sum())
print("Missing ends:", df.loc[base, "sector_end_utc"].isna().sum())

print("\nINVALID INTERVALS")
invalid = df[
    base
    & (
        df["sector_end_utc"] <= df["sector_start_utc"]
    )
]

print("Invalid intervals:", len(invalid))

print("\nFINAL COUNTS")
print("Base usable:", base.sum())
print(
    "With both timestamps:",
    (
        base
        & df["sector_start_utc"].notna()
        & df["sector_end_utc"].notna()
    ).sum()
)
print(
    "With positive duration and both timestamps:",
    (
        base
        & df["sector_start_utc"].notna()
        & df["sector_end_utc"].notna()
        & df["sector_duration_seconds"].gt(0)
    ).sum()
)

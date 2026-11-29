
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
    / "2024_R21_final_sector_eligibility_audit.csv"
)

sectors = pd.read_csv(SECTOR_FILE)
laps = pd.read_csv(LAP_FILE)

def as_bool(series):
    return (
        series.astype(str).str.strip().str.lower()
        .isin(["true", "1", "yes"])
    )

# Standard eligibility comes from the original lap records.
lap_eligibility = laps[
    ["Driver", "LapNumber", "standard_lap_eligible"]
].copy()

lap_eligibility["standard_lap_eligible"] = as_bool(
    lap_eligibility["standard_lap_eligible"]
)

# Join using the original lap identity.
df = sectors.merge(
    lap_eligibility,
    on=["Driver", "LapNumber"],
    how="left",
    validate="many_to_one",
    suffixes=("", "_original"),
)

if df["standard_lap_eligible_original"].isna().any():
    raise ValueError("Some sector records did not match original lap eligibility.")

df["context_available"] = as_bool(df["context_available"])
df["context_status_complete"] = as_bool(
    df["context_status_complete"]
)
df["after_race"] = as_bool(df["after_race"])
df["clipped_at_chequered"] = as_bool(
    df["clipped_at_chequered"]
)

df["sector_duration_seconds"] = pd.to_numeric(
    df["sector_duration_seconds"], errors="coerce"
)

# Apply filters sequentially so each exclusion is visible.
stages = []

def record_stage(name, mask):
    subset = df[mask]
    stages.append({
        "stage": name,
        "records": len(subset),
        "unique_drivers": subset["Driver"].nunique(),
    })

record_stage("All generated sector records", pd.Series(True, index=df.index))

mask = df["standard_lap_eligible_original"]
record_stage("Standard lap eligible", mask)

mask &= df["sector_duration_seconds"].notna()
mask &= df["sector_duration_seconds"] > 0
record_stage("Valid positive sector duration", mask)

mask &= df["context_available"]
record_stage("Context available", mask)

mask &= df["context_status_complete"]
record_stage("Complete status exposure", mask)

mask &= ~df["after_race"]
record_stage("Not after race", mask)

mask &= ~df["clipped_at_chequered"]
record_stage("Not clipped at chequered flag", mask)

audit = pd.DataFrame(stages)
audit.to_csv(OUTPUT, index=False)

print("\nFINAL SECTOR ELIGIBILITY")
print(audit.to_string(index=False))

eligible = df[mask].copy()

print("\nFINAL ELIGIBLE RECORDS:", len(eligible))
print("UNIQUE DRIVERS:", eligible["Driver"].nunique())

print("\nINTERRUPTION EXPOSURE IN ELIGIBLE RECORDS")

for column in [
    "has_yellow",
    "has_safety_car",
    "has_red_flag",
    "has_vsc",
]:
    if column in eligible.columns:
        print(
            column,
            int(as_bool(eligible[column]).sum())
        )

print("\nSECTOR DISTRIBUTION")
print(eligible["sector"].value_counts().sort_index())

print("\nSaved:", OUTPUT)

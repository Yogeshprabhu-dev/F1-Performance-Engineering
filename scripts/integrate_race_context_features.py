
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = ROOT / "data/processed/2024/features/lap_performance_features.csv"
CONTEXT_PATH = ROOT / "data/processed/2024/race_context/2024_R21_R_all_lap_context.csv"

OUTPUT_DIR = ROOT / "data/processed/2024/features"
OUTPUT_CSV = OUTPUT_DIR / "lap_performance_features_with_race_context.csv"
OUTPUT_PARQUET = OUTPUT_DIR / "lap_performance_features_with_race_context.parquet"

JOIN_KEYS = ["season", "round", "session", "Driver", "LapNumber"]

CONTEXT_COLUMNS = [
    "standard_lap_eligible",
    "lap_audit_group",
]

for sector in ["S1", "S2", "S3"]:
    CONTEXT_COLUMNS.extend([
        f"{sector}_context_available",
        f"{sector}_duration_seconds",
        f"{sector}_covered_seconds",
        f"{sector}_uncovered_seconds",
        f"{sector}_transition_count",
        f"{sector}_status_at_end",
        f"{sector}_after_race",
        f"{sector}_clipped_at_chequered",
    ])

    CONTEXT_COLUMNS.extend(
        f"{sector}_status_{status}_seconds"
        for status in [1, 2, 4, 5, 6, 7]
    )


def main():
    print("Loading datasets...")

    features = pd.read_csv(FEATURES_PATH, low_memory=False)
    context = pd.read_csv(CONTEXT_PATH, low_memory=False)

    print("Feature records:", len(features))
    print("Context records:", len(context))

    # Normalize the season column name.
    if "year" in context.columns and "season" not in context.columns:
        context = context.rename(columns={"year": "season"})

    required_features = JOIN_KEYS
    required_context = JOIN_KEYS + CONTEXT_COLUMNS

    for col in required_features:
        if col not in features.columns:
            raise ValueError(f"Missing feature column: {col}")

    for col in required_context:
        if col not in context.columns:
            raise ValueError(f"Missing context column: {col}")

    # Standardize key data types.
    for df in [features, context]:
        df["season"] = pd.to_numeric(df["season"], errors="raise").astype(int)
        df["round"] = pd.to_numeric(df["round"], errors="raise").astype(int)
        df["session"] = df["session"].astype(str).str.strip()
        df["Driver"] = df["Driver"].astype(str).str.strip()
        df["LapNumber"] = pd.to_numeric(
            df["LapNumber"], errors="raise"
        )

    # Filter to eligible context records only.
    context = context[
        context["standard_lap_eligible"].fillna(False).astype(bool)
    ].copy()

    # Validate unique composite keys.
    feature_duplicates = features.duplicated(JOIN_KEYS).sum()
    context_duplicates = context.duplicated(JOIN_KEYS).sum()

    print("\nCOMPOSITE KEY VALIDATION")
    print("Feature duplicates:", feature_duplicates)
    print("Context duplicates:", context_duplicates)

    if feature_duplicates or context_duplicates:
        raise ValueError("Composite join keys are not unique.")

    # Keep only required context columns.
    context_for_join = context[
        JOIN_KEYS + CONTEXT_COLUMNS
    ].copy()

    context_for_join["_race_context_joined"] = True

    original_count = len(features)

    print("\nJoining datasets...")

    enriched = features.merge(
        context_for_join,
        on=JOIN_KEYS,
        how="left",
        validate="one_to_one"
    )

    # Identify the target race.
    is_target_race = (
        enriched["season"].eq(2024)
        & enriched["round"].eq(21)
        & enriched["session"].eq("R")
    )

    joined = enriched["_race_context_joined"].fillna(False)

    checks = {
        "original_row_count_preserved": len(enriched) == original_count,
        "no_duplicate_composite_keys": not enriched.duplicated(JOIN_KEYS).any(),
        "target_race_rows_matched": (
            int((is_target_race & joined).sum())
            == int(is_target_race.sum())
        ),
        "no_context_outside_target_race": (
            not bool((joined & ~is_target_race).any())
        ),
        "all_target_rows_enriched": (
            not bool((is_target_race & ~joined).any())
        ),
    }

    print("\nINTEGRATION VALIDATION")

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    print("\nJOIN SUMMARY")
    print("Original rows:", original_count)
    print("Final rows:", len(enriched))
    print("Target race rows:", int(is_target_race.sum()))
    print("Successfully enriched:", int((is_target_race & joined).sum()))
    print("Other sessions:", int((~is_target_race).sum()))

    if not all(checks.values()):
        raise RuntimeError("Integration failed. Outputs were not saved.")

    enriched["race_context_enriched"] = joined

    enriched.drop(columns=["_race_context_joined"], inplace=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    enriched.to_csv(OUTPUT_CSV, index=False)
    enriched.to_parquet(OUTPUT_PARQUET, index=False)

    print("\nINTEGRATION SUCCESSFUL")
    print("CSV:", OUTPUT_CSV)
    print("Parquet:", OUTPUT_PARQUET)
    print("Final shape:", enriched.shape)


if __name__ == "__main__":
    main()

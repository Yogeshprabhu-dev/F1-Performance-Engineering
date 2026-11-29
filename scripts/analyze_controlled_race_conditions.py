
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "data/processed/2024/features/"
    "lap_performance_features_with_race_context.csv"
)

OUTPUT_DIR = ROOT / "reports/analysis"

SECTORS = {
    "S1": "sector1time_seconds",
    "S2": "sector2time_seconds",
    "S3": "sector3time_seconds",
}

STATUS_CODES = [1, 2, 4, 5, 6, 7]


def classify_condition(row, sector):
    values = {
        code: float(row[f"{sector}_status_{code}_seconds"] or 0)
        for code in STATUS_CODES
    }

    active = [
        code for code, seconds in values.items()
        if seconds > 0.001
    ]

    if not active:
        return "UNKNOWN"

    if active == [1]:
        return "CLEAR"

    if active == [2]:
        return "YELLOW"

    if 2 in active and all(code in [1, 2] for code in active):
        return "MIXED_CLEAR_YELLOW"

    if any(code in [4, 5, 6, 7] for code in active):
        return "SC_VSC_OR_RED"

    return "OTHER"


def main():
    print("Loading enriched race dataset...")

    df = pd.read_csv(INPUT, low_memory=False)

    race = df[
        df["race_context_enriched"].eq(True)
        & df["season"].eq(2024)
        & df["round"].eq(21)
        & df["session"].eq("R")
    ].copy()

    print("Race records:", len(race))

    required = [
        "Driver", "Compound", "TyreLife", "Stint",
        "LapNumber",
    ]

    for sector in SECTORS:
        required.extend([
            f"{sector}_context_available",
            f"{sector}_duration_seconds",
            f"{sector}_clipped_at_chequered",
            f"{sector}_after_race",
        ])
        required.extend(
            f"{sector}_status_{code}_seconds"
            for code in STATUS_CODES
        )

    missing = [col for col in required if col not in race.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    race["TyreLife"] = pd.to_numeric(
        race["TyreLife"], errors="coerce"
    )

    records = []

    for sector, time_column in SECTORS.items():
        for _, row in race.iterrows():

            if not bool(row[f"{sector}_context_available"]):
                continue

            if bool(row[f"{sector}_clipped_at_chequered"]):
                continue

            if bool(row[f"{sector}_after_race"]):
                continue

            sector_time = row[time_column]
            duration = row[f"{sector}_duration_seconds"]

            if pd.isna(sector_time) or pd.isna(duration):
                continue

            sector_time = float(sector_time)
            duration = float(duration)

            # Require a complete sector interval.
            if duration <= 0 or abs(sector_time - duration) > 0.25:
                continue

            condition = classify_condition(row, sector)

            tyre_life = row["TyreLife"]

            if condition not in ["CLEAR", "YELLOW"]:
                continue

            if pd.isna(tyre_life) or tyre_life <= 0:
                continue

            compound = str(row["Compound"]).upper().strip()

            if compound in ["NAN", "NONE", ""]:
                continue

            # Group tyre age into three-lap bands:
            # 1-3, 4-6, 7-9, etc.
            tyre_age_bin = int((tyre_life - 1) // 3)

            records.append({
                "Driver": row["Driver"],
                "Compound": compound,
                "Stint": row["Stint"],
                "LapNumber": row["LapNumber"],
                "TyreLife": tyre_life,
                "tyre_age_bin": tyre_age_bin,
                "sector": sector,
                "condition": condition,
                "sector_time_seconds": sector_time,
            })

    analysis = pd.DataFrame(records)

    if analysis.empty:
        raise RuntimeError("No comparable sector records found.")

    print("\nCOMPLETE SECTOR RECORDS")
    print("Records:", len(analysis))
    print(analysis["condition"].value_counts().to_string())

    # Count available condition samples.
    sample_counts = (
        analysis.groupby(
            ["sector", "condition"]
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    print("\nCONDITION SAMPLE COUNTS")
    print(sample_counts.to_string(index=False))

    # Compare conditions within the same driver,
    # compound and tyre-age band.
    group_keys = [
        "sector",
        "Driver",
        "Compound",
        "tyre_age_bin",
    ]

    strata = (
        analysis.groupby(group_keys + ["condition"])
        ["sector_time_seconds"]
        .agg(["count", "mean"])
        .unstack("condition")
    )

    # Keep only groups with both clear and yellow samples.
    if (
        "CLEAR" not in strata.columns.get_level_values(1)
        or "YELLOW" not in strata.columns.get_level_values(1)
    ):
        raise RuntimeError(
            "No strata contain both clear and yellow observations."
        )

    strata = strata.dropna(
        subset=[
            ("mean", "CLEAR"),
            ("mean", "YELLOW"),
        ]
    ).copy()

    strata = strata.reset_index()

    strata["clear_count"] = strata[("count", "CLEAR")]
    strata["yellow_count"] = strata[("count", "YELLOW")]

    strata["clear_mean_seconds"] = strata[("mean", "CLEAR")]
    strata["yellow_mean_seconds"] = strata[("mean", "YELLOW")]

    strata["yellow_minus_clear_seconds"] = (
        strata["yellow_mean_seconds"]
        - strata["clear_mean_seconds"]
    )

    # Give each comparable stratum a weight based on
    # the smaller of its two sample counts.
    strata["comparison_weight"] = strata[
        ["clear_count", "yellow_count"]
    ].min(axis=1)

    print("\nCONTROLLED COMPARISON STRATA:", len(strata))

    # Weighted descriptive comparison by sector.
    summaries = []

    for sector, group in strata.groupby("sector"):
        weights = group["comparison_weight"].to_numpy()
        differences = group[
            "yellow_minus_clear_seconds"
        ].to_numpy()

        weighted_difference = np.average(
            differences, weights=weights
        )

        summaries.append({
            "sector": sector,
            "comparable_strata": len(group),
            "matched_weight": int(weights.sum()),
            "yellow_minus_clear_seconds": weighted_difference,
            "positive_strata": int((differences > 0).sum()),
            "negative_strata": int((differences < 0).sum()),
            "equal_strata": int((differences == 0).sum()),
        })

    summary = pd.DataFrame(summaries)

    print("\nCONTROLLED CONDITION COMPARISON")
    print(summary.to_string(index=False))

    # Driver-level descriptive comparisons.
    driver_summary = (
        strata.groupby(["sector", "Driver"])
        .apply(
            lambda g: pd.Series({
                "comparable_strata": len(g),
                "weighted_difference_seconds": np.average(
                    g["yellow_minus_clear_seconds"],
                    weights=g["comparison_weight"]
                ),
                "comparison_weight": int(
                    g["comparison_weight"].sum()
                ),
            }),
            include_groups=False
        )
        .reset_index()
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    analysis.to_csv(
        OUTPUT_DIR / "2024_R21_controlled_sector_records.csv",
        index=False
    )

    strata.to_csv(
        OUTPUT_DIR / "2024_R21_controlled_comparison_strata.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "2024_R21_controlled_condition_summary.csv",
        index=False
    )

    driver_summary.to_csv(
        OUTPUT_DIR / "2024_R21_controlled_driver_comparison.csv",
        index=False
    )

    print("\nOUTPUT FILES CREATED")
    print("2024_R21_controlled_sector_records.csv")
    print("2024_R21_controlled_comparison_strata.csv")
    print("2024_R21_controlled_condition_summary.csv")
    print("2024_R21_controlled_driver_comparison.csv")

    print("\nCONTROLLED ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()

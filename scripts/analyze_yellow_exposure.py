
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

OTHER_STATUS_CODES = [4, 5, 6, 7]

EXPOSURE_BANDS = [
    "0%",
    ">0-25%",
    ">25-50%",
    ">50-75%",
    ">75-<100%",
    "100%",
]


def exposure_band(value):
    if value <= 0.001:
        return "0%"
    if value <= 25:
        return ">0-25%"
    if value <= 50:
        return ">25-50%"
    if value <= 75:
        return ">50-75%"
    if value < 99.999:
        return ">75-<100%"
    return "100%"


def main():
    print("Loading enriched feature dataset...")

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(INPUT, low_memory=False)

    race = df[
        df["race_context_enriched"].eq(True)
        & df["season"].eq(2024)
        & df["round"].eq(21)
        & df["session"].eq("R")
    ].copy()

    print("São Paulo race records:", len(race))

    required = [
        "Driver",
        "Compound",
        "TyreLife",
        "Stint",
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

    required.extend(SECTORS.values())

    missing = [col for col in required if col not in race.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    race["TyreLife"] = pd.to_numeric(
        race["TyreLife"], errors="coerce"
    )

    records = []

    print("\nBuilding complete-sector exposure records...")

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

            if duration <= 0:
                continue

            # Only use complete sector intervals.
            if abs(sector_time - duration) > 0.25:
                continue

            tyre_life = row["TyreLife"]

            if pd.isna(tyre_life) or tyre_life <= 0:
                continue

            compound = str(row["Compound"]).upper().strip()

            if compound in ["NAN", "NONE", ""]:
                continue

            status_seconds = {}

            for code in STATUS_CODES:
                value = row[f"{sector}_status_{code}_seconds"]

                status_seconds[code] = (
                    float(value) if pd.notna(value) else 0.0
                )

            # Exclude sectors exposed to SC, VSC or red-flag
            # status. They require a separate analysis.
            other_exposure = sum(
                status_seconds[code]
                for code in OTHER_STATUS_CODES
            )

            if other_exposure > 0.001:
                continue

            total_exposure = sum(status_seconds.values())

            if abs(total_exposure - duration) > 0.02:
                raise ValueError(
                    f"Exposure mismatch: {row['Driver']} "
                    f"Lap {row['LapNumber']} {sector}"
                )

            yellow_seconds = status_seconds[2]
            clear_seconds = status_seconds[1]

            yellow_percentage = (
                yellow_seconds / duration
            ) * 100

            clear_percentage = (
                clear_seconds / duration
            ) * 100

            if yellow_percentage < -0.001 or yellow_percentage > 100.001:
                raise ValueError("Invalid yellow exposure percentage.")

            # Same tyre age bands as the previous analysis.
            tyre_age_bin = int((tyre_life - 1) // 3)

            records.append({
                "Driver": row["Driver"],
                "Compound": compound,
                "Stint": row["Stint"],
                "LapNumber": row["LapNumber"],
                "TyreLife": tyre_life,
                "tyre_age_bin": tyre_age_bin,
                "sector": sector,
                "sector_time_seconds": sector_time,
                "sector_duration_seconds": duration,
                "yellow_seconds": yellow_seconds,
                "clear_seconds": clear_seconds,
                "yellow_exposure_pct": yellow_percentage,
                "clear_exposure_pct": clear_percentage,
                "exposure_band": exposure_band(yellow_percentage),
            })

    analysis = pd.DataFrame(records)

    if analysis.empty:
        raise RuntimeError("No usable sector records found.")

    analysis["exposure_band"] = pd.Categorical(
        analysis["exposure_band"],
        categories=EXPOSURE_BANDS,
        ordered=True
    )

    print("Usable complete sectors:", len(analysis))

    # --------------------------------------------------
    # 1. Exposure distribution
    # --------------------------------------------------

    distribution = (
        analysis.groupby(
            ["sector", "exposure_band"],
            observed=False
        )
        .agg(
            sample_count=("sector_time_seconds", "size"),
            mean_yellow_exposure_pct=("yellow_exposure_pct", "mean"),
            median_yellow_exposure_pct=("yellow_exposure_pct", "median"),
            mean_sector_time_seconds=("sector_time_seconds", "mean"),
            median_sector_time_seconds=("sector_time_seconds", "median"),
        )
        .reset_index()
    )

    print("\nYELLOW EXPOSURE DISTRIBUTION")
    print(distribution.to_string(index=False))

    # --------------------------------------------------
    # 2. Within-driver and tyre-controlled comparison
    # --------------------------------------------------

    strata_keys = [
        "sector",
        "Driver",
        "Compound",
        "Stint",
        "tyre_age_bin",
    ]

    # First calculate clear-track baseline for each stratum.
    clear = (
        analysis[analysis["exposure_band"] == "0%"]
        .groupby(strata_keys)
        .agg(
            clear_count=("sector_time_seconds", "size"),
            clear_mean_seconds=("sector_time_seconds", "mean"),
        )
        .reset_index()
    )

    # Calculate mean time and sample count in each exposed band.
    exposed = (
        analysis[analysis["exposure_band"] != "0%"]
        .groupby(strata_keys + ["exposure_band"], observed=True)
        .agg(
            exposed_count=("sector_time_seconds", "size"),
            exposed_mean_seconds=("sector_time_seconds", "mean"),
            mean_yellow_exposure_pct=("yellow_exposure_pct", "mean"),
        )
        .reset_index()
    )

    comparisons = exposed.merge(
        clear,
        on=strata_keys,
        how="inner",
        validate="many_to_one"
    )

    comparisons["yellow_minus_clear_seconds"] = (
        comparisons["exposed_mean_seconds"]
        - comparisons["clear_mean_seconds"]
    )

    comparisons["comparison_weight"] = comparisons[
        ["clear_count", "exposed_count"]
    ].min(axis=1)

    comparisons["exposure_band"] = comparisons[
        "exposure_band"
    ].astype(str)

    print("\nCONTROLLED COMPARISON GROUPS:", len(comparisons))

    if comparisons.empty:
        print(
            "WARNING: No matching clear-track baseline groups. "
            "Controlled comparisons cannot be calculated."
        )

    # --------------------------------------------------
    # 3. Controlled summary by sector and exposure band
    # --------------------------------------------------

    controlled_rows = []

    for (sector, band), group in comparisons.groupby(
        ["sector", "exposure_band"],
        observed=True
    ):
        weights = group["comparison_weight"].to_numpy()
        differences = group[
            "yellow_minus_clear_seconds"
        ].to_numpy()

        controlled_rows.append({
            "sector": sector,
            "exposure_band": band,
            "comparable_strata": len(group),
            "matched_weight": int(weights.sum()),
            "weighted_difference_seconds": np.average(
                differences,
                weights=weights
            ),
            "positive_strata": int((differences > 0).sum()),
            "negative_strata": int((differences < 0).sum()),
            "equal_strata": int((differences == 0).sum()),
        })

    controlled_summary = pd.DataFrame(controlled_rows)

    print("\nCONTROLLED EXPOSURE COMPARISON")

    if not controlled_summary.empty:
        print(controlled_summary.to_string(index=False))
    else:
        print("No controlled results available.")

    # --------------------------------------------------
    # 4. Save outputs
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    analysis.to_csv(
        OUTPUT_DIR / "2024_R21_yellow_exposure_records.csv",
        index=False
    )

    distribution.to_csv(
        OUTPUT_DIR / "2024_R21_yellow_exposure_distribution.csv",
        index=False
    )

    comparisons.to_csv(
        OUTPUT_DIR / "2024_R21_yellow_exposure_controlled_strata.csv",
        index=False
    )

    controlled_summary.to_csv(
        OUTPUT_DIR / "2024_R21_yellow_exposure_controlled_summary.csv",
        index=False
    )

    print("\nOUTPUT FILES CREATED")
    print("2024_R21_yellow_exposure_records.csv")
    print("2024_R21_yellow_exposure_distribution.csv")
    print("2024_R21_yellow_exposure_controlled_strata.csv")
    print("2024_R21_yellow_exposure_controlled_summary.csv")

    print("\nEXPOSURE ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()

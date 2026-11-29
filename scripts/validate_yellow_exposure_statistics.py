
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "reports/analysis/"
    "2024_R21_yellow_exposure_records.csv"
)

OUTPUT_DIR = ROOT / "reports/analysis"

BOOTSTRAP_ITERATIONS = 2000
RANDOM_SEED = 42

MIN_SUPPORT_LEVELS = [1, 2, 3, 5]

STRATA_KEYS = [
    "sector",
    "Driver",
    "Compound",
    "Stint",
    "tyre_age_bin",
]


def build_comparisons(records):
    clear = (
        records[records["exposure_band"] == "0%"]
        .groupby(STRATA_KEYS)
        .agg(
            clear_count=("sector_time_seconds", "size"),
            clear_mean=("sector_time_seconds", "mean"),
        )
        .reset_index()
    )

    exposed = (
        records[records["exposure_band"] != "0%"]
        .groupby(STRATA_KEYS + ["exposure_band"])
        .agg(
            exposed_count=("sector_time_seconds", "size"),
            exposed_mean=("sector_time_seconds", "mean"),
            mean_yellow_exposure_pct=("yellow_exposure_pct", "mean"),
        )
        .reset_index()
    )

    comparisons = exposed.merge(
        clear,
        on=STRATA_KEYS,
        how="inner",
        validate="many_to_one",
    )

    comparisons["difference_seconds"] = (
        comparisons["exposed_mean"] - comparisons["clear_mean"]
    )

    comparisons["matched_weight"] = comparisons[
        ["clear_count", "exposed_count"]
    ].min(axis=1)

    return comparisons


def weighted_difference(data):
    weights = data["matched_weight"].to_numpy(dtype=float)
    values = data["difference_seconds"].to_numpy(dtype=float)

    if len(values) == 0 or weights.sum() == 0:
        return np.nan

    return float(np.average(values, weights=weights))


def cluster_bootstrap(data, rng):
    """
    Resample drivers, retaining all comparison strata for
    each selected driver. This accounts for repeated strata
    belonging to the same driver better than row-level sampling.
    """

    drivers = data["Driver"].dropna().unique()

    if len(drivers) < 2:
        return None

    estimates = []

    for _ in range(BOOTSTRAP_ITERATIONS):
        sampled_drivers = rng.choice(
            drivers,
            size=len(drivers),
            replace=True,
        )

        pieces = [
            data[data["Driver"] == driver]
            for driver in sampled_drivers
        ]

        sample = pd.concat(pieces, ignore_index=True)

        estimate = weighted_difference(sample)

        if np.isfinite(estimate):
            estimates.append(estimate)

    if len(estimates) < BOOTSTRAP_ITERATIONS * 0.8:
        return None

    return {
        "ci_lower": float(np.quantile(estimates, 0.025)),
        "ci_upper": float(np.quantile(estimates, 0.975)),
        "bootstrap_iterations": len(estimates),
    }


def main():
    print("Loading yellow-exposure records...")

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    records = pd.read_csv(INPUT, low_memory=False)

    required = (
        STRATA_KEYS
        + [
            "sector_time_seconds",
            "yellow_exposure_pct",
            "exposure_band",
        ]
    )

    missing = [col for col in required if col not in records.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    records["sector_time_seconds"] = pd.to_numeric(
        records["sector_time_seconds"], errors="coerce"
    )

    records["yellow_exposure_pct"] = pd.to_numeric(
        records["yellow_exposure_pct"], errors="coerce"
    )

    records["Stint"] = pd.to_numeric(
        records["Stint"], errors="coerce"
    )

    records["tyre_age_bin"] = pd.to_numeric(
        records["tyre_age_bin"], errors="coerce"
    )

    records = records.dropna(
        subset=required
    ).copy()

    print("Usable records:", len(records))

    comparisons = build_comparisons(records)

    print("Matched comparison strata:", len(comparisons))

    if comparisons.empty:
        raise RuntimeError("No matched comparison groups found.")

    rng = np.random.default_rng(RANDOM_SEED)

    # --------------------------------------------------
    # 1. Bootstrap confidence intervals
    # --------------------------------------------------

    bootstrap_rows = []

    print("\nCalculating driver-cluster bootstrap intervals...")

    for (sector, band), group in comparisons.groupby(
        ["sector", "exposure_band"],
        observed=True,
    ):
        estimate = weighted_difference(group)

        drivers = group["Driver"].nunique()

        result = cluster_bootstrap(group, rng)

        if result is None:
            lower = np.nan
            upper = np.nan
            bootstrap_count = 0
            ci_status = "INSUFFICIENT_DRIVER_CLUSTERS"
        else:
            lower = result["ci_lower"]
            upper = result["ci_upper"]
            bootstrap_count = result["bootstrap_iterations"]
            ci_status = "EXPLORATORY_CLUSTER_BOOTSTRAP"

        bootstrap_rows.append({
            "sector": sector,
            "exposure_band": band,
            "comparison_strata": len(group),
            "drivers": drivers,
            "matched_weight": int(group["matched_weight"].sum()),
            "weighted_difference_seconds": estimate,
            "ci_95_lower": lower,
            "ci_95_upper": upper,
            "bootstrap_iterations": bootstrap_count,
            "ci_status": ci_status,
        })

    bootstrap_summary = pd.DataFrame(bootstrap_rows)

    # --------------------------------------------------
    # 2. Minimum-support sensitivity analysis
    # --------------------------------------------------

    sensitivity_rows = []

    for minimum_support in MIN_SUPPORT_LEVELS:

        selected = comparisons[
            comparisons["matched_weight"] >= minimum_support
        ]

        for (sector, band), group in selected.groupby(
            ["sector", "exposure_band"],
            observed=True,
        ):
            sensitivity_rows.append({
                "minimum_matched_support": minimum_support,
                "sector": sector,
                "exposure_band": band,
                "retained_strata": len(group),
                "retained_drivers": group["Driver"].nunique(),
                "matched_weight": int(group["matched_weight"].sum()),
                "weighted_difference_seconds": weighted_difference(group),
            })

    sensitivity = pd.DataFrame(sensitivity_rows)

    # --------------------------------------------------
    # 3. Overall diagnostics
    # --------------------------------------------------

    diagnostics = pd.DataFrame([{
        "input_records": len(records),
        "matched_strata": len(comparisons),
        "unique_drivers": comparisons["Driver"].nunique(),
        "sectors_compared": comparisons["sector"].nunique(),
        "exposure_groups_compared": comparisons["exposure_band"].nunique(),
        "bootstrap_iterations_requested": BOOTSTRAP_ITERATIONS,
        "random_seed": RANDOM_SEED,
    }])

    # --------------------------------------------------
    # 4. Save reports
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    comparisons.to_csv(
        OUTPUT_DIR / "2024_R21_statistical_matched_strata.csv",
        index=False,
    )

    bootstrap_summary.to_csv(
        OUTPUT_DIR / "2024_R21_yellow_exposure_bootstrap_ci.csv",
        index=False,
    )

    sensitivity.to_csv(
        OUTPUT_DIR / "2024_R21_yellow_exposure_sensitivity.csv",
        index=False,
    )

    diagnostics.to_csv(
        OUTPUT_DIR / "2024_R21_yellow_exposure_validation_diagnostics.csv",
        index=False,
    )

    print("\nBOOTSTRAP CONFIDENCE INTERVALS")
    print(bootstrap_summary.to_string(index=False))

    print("\nMINIMUM SUPPORT SENSITIVITY")
    print(sensitivity.to_string(index=False))

    print("\nDIAGNOSTICS")
    print(diagnostics.to_string(index=False))

    print("\nSTATISTICAL VALIDATION COMPLETED")
    print("Reports saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

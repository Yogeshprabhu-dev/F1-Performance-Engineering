
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from wildboottest.wildboottest import wildboottest


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "reports/analysis/"
    "2024_R21_yellow_exposure_records.csv"
)

OUTPUT = (
    ROOT / "reports/analysis/"
    "2024_R21_independent_wild_bootstrap_validation.csv"
)

ERROR_OUTPUT = (
    ROOT / "reports/analysis/"
    "2024_R21_independent_wild_bootstrap_errors.csv"
)

SECTORS = ["S1", "S2", "S3"]

FORMULA = (
    "sector_time_seconds ~ "
    "yellow_exposure_pct + TyreLife + LapNumber + "
    "C(Driver) + C(Compound) + C(Stint)"
)

BOOTSTRAP_VARIANTS = ["11", "31", "13", "33"]

REPLICATIONS = 9999
SEED = 20241103

PARAMETER = "yellow_exposure_pct"


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    if not INPUT.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT}"
        )

    df = pd.read_csv(INPUT, low_memory=False)

    required = [
        "Driver",
        "Compound",
        "Stint",
        "LapNumber",
        "TyreLife",
        "sector",
        "sector_time_seconds",
        "yellow_exposure_pct",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    numeric_columns = [
        "LapNumber",
        "TyreLife",
        "sector_time_seconds",
        "yellow_exposure_pct",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    original_count = len(df)

    df = df.dropna(
        subset=required
    ).copy()

    for column in [
        "Driver",
        "Compound",
        "Stint",
        "sector",
    ]:
        df[column] = df[column].astype(str)

    if not df["yellow_exposure_pct"].between(
        0, 100
    ).all():
        raise ValueError(
            "Yellow exposure must be between 0 and 100."
        )

    print("Original records:", original_count)
    print("Valid records:", len(df))
    print("Excluded records:", original_count - len(df))

    return df


# ============================================================
# RUN ONE SECTOR
# ============================================================

def run_sector(data, sector):

    rows = []
    errors = []

    subset = (
        data[data["sector"] == sector]
        .copy()
        .reset_index(drop=True)
    )

    if subset.empty:
        raise ValueError(
            f"No observations found for {sector}"
        )

    driver_count = subset["Driver"].nunique()

    if driver_count < 10:
        raise ValueError(
            f"Too few driver clusters for {sector}"
        )

    if subset[PARAMETER].nunique() < 2:
        raise ValueError(
            f"No yellow exposure variation for {sector}"
        )

    print("\n" + "=" * 75)
    print("SECTOR:", sector)
    print("=" * 75)

    print("Observations:", len(subset))
    print("Driver clusters:", driver_count)

    # --------------------------------------------------------
    # CONVENTIONAL CLUSTER ROBUST MODEL
    # --------------------------------------------------------

    fitted = smf.ols(
        FORMULA,
        data=subset
    ).fit(
        cov_type="cluster",
        cov_kwds={
            "groups": subset["Driver"],
            "use_correction": True,
        },
        use_t=True,
    )

    conventional_beta = float(
        fitted.params[PARAMETER]
    )

    conventional_se = float(
        fitted.bse[PARAMETER]
    )

    conventional_p = float(
        fitted.pvalues[PARAMETER]
    )

    print("\nConventional cluster-robust reference")

    print("Coefficient:", conventional_beta)
    print("Standard error:", conventional_se)
    print("P-value:", conventional_p)

    # --------------------------------------------------------
    # NUMERIC CLUSTER IDENTIFIERS
    # --------------------------------------------------------

    driver_cluster_codes = (
        subset["Driver"]
        .astype("category")
        .cat.codes
        .to_numpy(dtype=np.int64)
    )

    if len(np.unique(driver_cluster_codes)) != driver_count:
        raise RuntimeError(
            "Driver cluster encoding validation failed."
        )

    if driver_cluster_codes.dtype != np.int64:
        raise RuntimeError(
            "Cluster identifiers must be int64."
        )

    print(
        "Numeric cluster IDs:",
        len(np.unique(driver_cluster_codes))
    )

    # Unfitted statsmodels model required by wildboottest.
    model = smf.ols(
        FORMULA,
        data=subset
    )

    # --------------------------------------------------------
    # INDEPENDENT WILD CLUSTER BOOTSTRAP
    # --------------------------------------------------------

    for variant in BOOTSTRAP_VARIANTS:

        print(
            f"\nRunning WCR bootstrap variant {variant}..."
        )

        try:

            result = wildboottest(
                model,
                param=PARAMETER,
                cluster=driver_cluster_codes,
                B=REPLICATIONS,
                weights_type="webb",
                impose_null=True,
                bootstrap_type=variant,
                seed=SEED,
                adj=True,
                cluster_adj=True,
                show=False,
            )

            if PARAMETER not in result.index:
                raise ValueError(
                    "Expected coefficient missing from bootstrap output."
                )

            statistic = float(
                result.loc[
                    PARAMETER,
                    "statistic"
                ]
            )

            p_value = float(
                result.loc[
                    PARAMETER,
                    "p-value"
                ]
            )

            if not np.isfinite(statistic):
                raise ValueError(
                    "Non-finite bootstrap statistic."
                )

            if not np.isfinite(p_value) or not 0 <= p_value <= 1:
                raise ValueError(
                    "Invalid bootstrap p-value."
                )

            row = {
                "sector": sector,
                "variant": variant,
                "observations": len(subset),
                "driver_clusters": driver_count,
                "replications": REPLICATIONS,
                "seed": SEED,
                "weights": "Webb",
                "impose_null": True,
                "coefficient_per_percentage_point": (
                    conventional_beta
                ),
                "effect_per_10_percentage_points": (
                    conventional_beta * 10
                ),
                "conventional_cluster_se": (
                    conventional_se
                ),
                "conventional_cluster_p_value": (
                    conventional_p
                ),
                "independent_bootstrap_t_statistic": (
                    statistic
                ),
                "independent_bootstrap_p_value": (
                    p_value
                ),
                "status": "SUCCESS",
                "error": "",
            }

            rows.append(row)

            print(
                "Bootstrap t-statistic:",
                statistic
            )

            print(
                "Bootstrap p-value:",
                p_value
            )

        except Exception as exc:

            error_message = (
                f"{type(exc).__name__}: {exc}"
            )

            print(
                "BOOTSTRAP FAILED:",
                error_message
            )

            errors.append({
                "sector": sector,
                "variant": variant,
                "error": error_message,
            })

            rows.append({
                "sector": sector,
                "variant": variant,
                "observations": len(subset),
                "driver_clusters": driver_count,
                "replications": REPLICATIONS,
                "seed": SEED,
                "weights": "Webb",
                "impose_null": True,
                "coefficient_per_percentage_point": (
                    conventional_beta
                ),
                "effect_per_10_percentage_points": (
                    conventional_beta * 10
                ),
                "conventional_cluster_se": (
                    conventional_se
                ),
                "conventional_cluster_p_value": (
                    conventional_p
                ),
                "independent_bootstrap_t_statistic": np.nan,
                "independent_bootstrap_p_value": np.nan,
                "status": "FAILED",
                "error": error_message,
            })

    return rows, errors


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("INDEPENDENT WILD CLUSTER BOOTSTRAP VALIDATION")
    print("=" * 75)

    print("Input:", INPUT)
    print("Replications:", REPLICATIONS)
    print("Seed:", SEED)
    print("Weights: Webb")
    print(
        "Variants:",
        ", ".join(BOOTSTRAP_VARIANTS)
    )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    print("\nInput observations:", len(df))
    print(
        "Unique drivers:",
        df["Driver"].nunique()
    )

    all_rows = []
    all_errors = []

    for sector in SECTORS:

        rows, errors = run_sector(
            df,
            sector
        )

        all_rows.extend(rows)
        all_errors.extend(errors)

    results = pd.DataFrame(all_rows)

    # --------------------------------------------------------
    # HOLM MULTIPLE TESTING CORRECTION
    # --------------------------------------------------------

    results["holm_adjusted_p_value"] = np.nan

    for variant in BOOTSTRAP_VARIANTS:

        mask = (
            (results["variant"] == variant)
            & results["independent_bootstrap_p_value"].notna()
        )

        if mask.sum() == len(SECTORS):

            adjusted = multipletests(
                results.loc[
                    mask,
                    "independent_bootstrap_p_value"
                ],
                method="holm",
            )[1]

            results.loc[
                mask,
                "holm_adjusted_p_value"
            ] = adjusted

        else:
            print(
                f"\nHolm correction skipped for variant {variant}: "
                "not all three sector results succeeded."
            )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results.to_csv(
        OUTPUT,
        index=False
    )

    if all_errors:

        pd.DataFrame(all_errors).to_csv(
            ERROR_OUTPUT,
            index=False
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("INDEPENDENT BOOTSTRAP SUMMARY")
    print("=" * 75)

    display_columns = [
        "sector",
        "variant",
        "independent_bootstrap_t_statistic",
        "independent_bootstrap_p_value",
        "holm_adjusted_p_value",
        "status",
    ]

    print(
        results[display_columns].to_string(
            index=False
        )
    )

    print("\nSaved results:", OUTPUT)

    if all_errors:
        print("Saved errors:", ERROR_OUTPUT)

    success_count = (
        results["status"] == "SUCCESS"
    ).sum()

    failure_count = (
        results["status"] == "FAILED"
    ).sum()

    print("\nSuccessful tests:", success_count)
    print("Failed tests:", failure_count)

    if failure_count == 0:
        print(
            "\nINDEPENDENT BOOTSTRAP RUN COMPLETED."
        )
    else:
        print(
            "\nBOOTSTRAP RUN COMPLETED WITH FAILURES."
        )


if __name__ == "__main__":
    main()

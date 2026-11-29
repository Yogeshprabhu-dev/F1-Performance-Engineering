
from pathlib import Path
import warnings

import pandas as pd
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "reports/analysis/"
    "2024_R21_yellow_exposure_records.csv"
)

OUTPUT_DIR = ROOT / "reports/analysis"

SECTORS = ["S1", "S2", "S3"]

REQUIRED_COLUMNS = [
    "Driver",
    "Compound",
    "Stint",
    "LapNumber",
    "TyreLife",
    "sector",
    "sector_time_seconds",
    "yellow_exposure_pct",
]


def main():
    print("Loading complete-sector observations...")

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(INPUT, low_memory=False)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Convert numeric variables explicitly.
    numeric_columns = [
        "Stint",
        "LapNumber",
        "TyreLife",
        "sector_time_seconds",
        "yellow_exposure_pct",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Do not silently replace missing model values.
    before = len(df)

    df = df.dropna(subset=REQUIRED_COLUMNS).copy()

    print("Input records:", before)
    print("Records with complete model variables:", len(df))
    print("Excluded for missing model variables:", before - len(df))

    if df.empty:
        raise RuntimeError("No usable observations.")

    df["Driver"] = df["Driver"].astype(str)
    df["Compound"] = df["Compound"].astype(str)
    df["Stint"] = df["Stint"].astype(str)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    coefficient_rows = []
    diagnostics_rows = []
    summary_text = []

    for sector in SECTORS:

        print(f"\n{'=' * 65}")
        print(f"REGRESSION MODEL: {sector}")
        print("=" * 65)

        data = df[df["sector"] == sector].copy()

        if len(data) < 100:
            print("Insufficient observations. Skipping.")
            continue

        driver_count = data["Driver"].nunique()

        if driver_count < 10:
            print("Too few driver clusters. Skipping.")
            continue

        if data["yellow_exposure_pct"].nunique() < 2:
            print("Yellow exposure has no variation. Skipping.")
            continue

        formula = (
            "sector_time_seconds ~ "
            "yellow_exposure_pct + "
            "TyreLife + "
            "LapNumber + "
            "C(Driver) + "
            "C(Compound) + "
            "C(Stint)"
        )

        print("Observations:", len(data))
        print("Drivers:", driver_count)
        print("Compounds:", data["Compound"].nunique())
        print("Stints:", data["Stint"].nunique())

        print("\nFitting OLS with driver-clustered standard errors...")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            model = smf.ols(
                formula=formula,
                data=data
            ).fit(
                cov_type="cluster",
                cov_kwds={
                    "groups": data["Driver"],
                    "use_correction": True,
                },
                use_t=True,
            )

        for warning in caught:
            print("MODEL WARNING:", str(warning.message))

        # Yellow exposure coefficient.
        term = "yellow_exposure_pct"

        if term not in model.params.index:
            print("Yellow exposure coefficient unavailable.")
            continue

        beta = float(model.params[term])
        p_value = float(model.pvalues[term])

        confidence = model.conf_int().loc[term]

        lower = float(confidence.iloc[0])
        upper = float(confidence.iloc[1])

        # Convert the coefficient to a 10 percentage-point
        # increase in yellow exposure.
        coefficient_rows.append({
            "sector": sector,
            "observations": len(data),
            "driver_clusters": driver_count,
            "yellow_beta_seconds_per_percentage_point": beta,
            "effect_seconds_per_10_percentage_points": beta * 10,
            "ci_95_lower_per_10_percentage_points": lower * 10,
            "ci_95_upper_per_10_percentage_points": upper * 10,
            "p_value": p_value,
            "r_squared": float(model.rsquared),
            "adjusted_r_squared": float(model.rsquared_adj),
            "method": "OLS with driver-clustered standard errors",
        })

        diagnostics_rows.append({
            "sector": sector,
            "observations": len(data),
            "drivers": driver_count,
            "mean_sector_time_seconds": data[
                "sector_time_seconds"
            ].mean(),
            "mean_yellow_exposure_pct": data[
                "yellow_exposure_pct"
            ].mean(),
            "maximum_yellow_exposure_pct": data[
                "yellow_exposure_pct"
            ].max(),
            "zero_exposure_records": int(
                (data["yellow_exposure_pct"] == 0).sum()
            ),
            "nonzero_exposure_records": int(
                (data["yellow_exposure_pct"] > 0).sum()
            ),
            "r_squared": float(model.rsquared),
            "adjusted_r_squared": float(model.rsquared_adj),
        })

        text = (
            f"\n\n{'=' * 65}\n"
            f"SECTOR: {sector}\n"
            f"{'=' * 65}\n"
            f"{model.summary()}\n"
        )

        summary_text.append(text)

        print("\nYELLOW EXPOSURE EFFECT")
        print(f"Coefficient per 1 percentage point: {beta:.6f} seconds")
        print(f"Effect per 10 percentage points: {beta * 10:.4f} seconds")
        print(f"95% CI per 10 points: [{lower * 10:.4f}, {upper * 10:.4f}]")
        print(f"P-value: {p_value:.6f}")
        print(f"R-squared: {model.rsquared:.4f}")

    if not coefficient_rows:
        raise RuntimeError("No sector regression models completed.")

    coefficients = pd.DataFrame(coefficient_rows)
    diagnostics = pd.DataFrame(diagnostics_rows)

    coefficients.to_csv(
        OUTPUT_DIR / "2024_R21_yellow_exposure_regression.csv",
        index=False,
    )

    diagnostics.to_csv(
        OUTPUT_DIR / "2024_R21_yellow_exposure_regression_diagnostics.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "2024_R21_yellow_exposure_regression_summaries.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            "SÃO PAULO 2024 - YELLOW EXPOSURE REGRESSION\n"
            "Exploratory observational analysis\n"
        )

        file.writelines(summary_text)

    print("\n" + "=" * 65)
    print("REGRESSION RESULTS")
    print("=" * 65)

    print(coefficients.to_string(index=False))

    print("\nMODEL DIAGNOSTICS")
    print(diagnostics.to_string(index=False))

    print("\nOUTPUT FILES")
    print("2024_R21_yellow_exposure_regression.csv")
    print("2024_R21_yellow_exposure_regression_diagnostics.csv")
    print("2024_R21_yellow_exposure_regression_summaries.txt")

    print("\nREGRESSION ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()

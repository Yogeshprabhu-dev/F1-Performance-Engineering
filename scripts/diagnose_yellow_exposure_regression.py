
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import dmatrices
from statsmodels.stats.outliers_influence import variance_inflation_factor


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "reports/analysis/"
    "2024_R21_yellow_exposure_records.csv"
)

OUTPUT = ROOT / "reports/analysis"

SECTORS = ["S1", "S2", "S3"]

REQUIRED = [
    "Driver",
    "Compound",
    "Stint",
    "LapNumber",
    "TyreLife",
    "sector",
    "sector_time_seconds",
    "yellow_exposure_pct",
]

FULL_FORMULA = (
    "sector_time_seconds ~ "
    "yellow_exposure_pct + TyreLife + LapNumber + "
    "C(Driver) + C(Compound) + C(Stint)"
)

REDUCED_FORMULA = (
    "sector_time_seconds ~ "
    "yellow_exposure_pct + TyreLife + "
    "C(Driver) + C(Compound)"
)


def load_data():
    df = pd.read_csv(INPUT, low_memory=False)

    missing = [col for col in REQUIRED if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    numeric = [
        "LapNumber",
        "TyreLife",
        "sector_time_seconds",
        "yellow_exposure_pct",
    ]

    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=REQUIRED).copy()

    for col in ["Driver", "Compound", "Stint", "sector"]:
        df[col] = df[col].astype(str)

    if (df["yellow_exposure_pct"] < 0).any():
        raise ValueError("Negative yellow exposure detected.")

    if (df["yellow_exposure_pct"] > 100).any():
        raise ValueError("Yellow exposure exceeds 100%.")

    return df


def driver_exposure_audit(df):
    rows = []

    for sector in SECTORS:
        data = df[df["sector"] == sector]

        for driver, group in data.groupby("Driver"):
            exposed = group[group["yellow_exposure_pct"] > 0]

            rows.append({
                "sector": sector,
                "Driver": driver,
                "total_records": len(group),
                "exposed_records": len(exposed),
                "zero_exposure_records": int(
                    (group["yellow_exposure_pct"] == 0).sum()
                ),
                "exposure_percentage_of_records": (
                    len(exposed) / len(group) * 100
                ),
                "total_yellow_exposure_pct_points": (
                    group["yellow_exposure_pct"].sum()
                ),
                "mean_yellow_exposure_pct": (
                    group["yellow_exposure_pct"].mean()
                ),
                "maximum_yellow_exposure_pct": (
                    group["yellow_exposure_pct"].max()
                ),
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT / "2024_R21_yellow_exposure_by_driver.csv",
        index=False,
    )

    return result


def design_matrix_audit(df):
    rows = []

    for sector in SECTORS:
        data = df[df["sector"] == sector].copy()

        y, X = dmatrices(
            FULL_FORMULA,
            data=data,
            return_type="dataframe",
        )

        matrix_rank = int(np.linalg.matrix_rank(X.to_numpy()))
        columns = X.shape[1]
        singular_values = np.linalg.svd(
            X.to_numpy(),
            compute_uv=False,
        )

        smallest = float(singular_values.min())
        largest = float(singular_values.max())

        rows.append({
            "sector": sector,
            "observations": len(data),
            "design_matrix_columns": columns,
            "matrix_rank": matrix_rank,
            "rank_deficiency": columns - matrix_rank,
            "full_column_rank": matrix_rank == columns,
            "smallest_singular_value": smallest,
            "largest_singular_value": largest,
            "raw_condition_number": (
                largest / smallest if smallest > 0 else np.inf
            ),
        })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT / "2024_R21_regression_design_matrix_audit.csv",
        index=False,
    )

    return result


def numeric_vif_audit(df):
    rows = []

    numeric_columns = [
        "yellow_exposure_pct",
        "TyreLife",
        "LapNumber",
    ]

    for sector in SECTORS:
        data = df[df["sector"] == sector][numeric_columns].copy()

        # Standardize numeric columns for a more interpretable
        # numerical diagnostic. Constant columns are excluded.
        std = data.std(ddof=0)
        usable = [col for col in numeric_columns if std[col] > 0]

        standardized = (
            data[usable] - data[usable].mean()
        ) / data[usable].std(ddof=0)

        for index, column in enumerate(usable):
            try:
                vif = variance_inflation_factor(
                    standardized.to_numpy(),
                    index,
                )
            except Exception:
                vif = np.nan

            rows.append({
                "sector": sector,
                "variable": column,
                "VIF": float(vif),
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT / "2024_R21_regression_numeric_vif.csv",
        index=False,
    )

    return result


def model_comparison(df):
    rows = []

    for sector in SECTORS:
        data = df[df["sector"] == sector].copy()

        for model_name, formula in [
            ("full", FULL_FORMULA),
            ("reduced", REDUCED_FORMULA),
        ]:
            model = smf.ols(formula, data=data).fit()

            beta = float(model.params["yellow_exposure_pct"])

            rows.append({
                "sector": sector,
                "model": model_name,
                "observations": len(data),
                "drivers": data["Driver"].nunique(),
                "yellow_beta_per_percentage_point": beta,
                "effect_per_10_percentage_points": beta * 10,
                "r_squared": float(model.rsquared),
                "adjusted_r_squared": float(model.rsquared_adj),
                "aic": float(model.aic),
                "bic": float(model.bic),
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT / "2024_R21_yellow_exposure_model_comparison.csv",
        index=False,
    )

    return result


def leave_one_driver_out(df):
    rows = []

    for sector in SECTORS:
        data = df[df["sector"] == sector].copy()

        full_model = smf.ols(FULL_FORMULA, data=data).fit()
        full_beta = float(full_model.params["yellow_exposure_pct"])

        for driver in sorted(data["Driver"].unique()):
            subset = data[data["Driver"] != driver].copy()

            if subset["yellow_exposure_pct"].nunique() < 2:
                continue

            try:
                model = smf.ols(
                    FULL_FORMULA,
                    data=subset,
                ).fit()

                beta = float(
                    model.params["yellow_exposure_pct"]
                )

                rows.append({
                    "sector": sector,
                    "excluded_driver": driver,
                    "remaining_drivers": subset["Driver"].nunique(),
                    "full_model_beta": full_beta,
                    "leave_one_driver_out_beta": beta,
                    "effect_per_10_percentage_points": beta * 10,
                    "change_from_full_beta": beta - full_beta,
                    "absolute_change": abs(beta - full_beta),
                })

            except Exception as exc:
                print(
                    f"LODO warning: {sector}, {driver}: {exc}"
                )

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT / "2024_R21_yellow_exposure_leave_one_driver_out.csv",
        index=False,
    )

    return result


def print_section(title, result):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)
    print(result.to_string(index=False))


def main():
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    df = load_data()

    print("YELLOW EXPOSURE REGRESSION DIAGNOSTICS")
    print("Input records:", len(df))
    print("Drivers:", df["Driver"].nunique())

    exposure = driver_exposure_audit(df)
    design = design_matrix_audit(df)
    vif = numeric_vif_audit(df)
    comparison = model_comparison(df)
    lodo = leave_one_driver_out(df)

    print_section("DRIVER EXPOSURE AUDIT", exposure)
    print_section("DESIGN MATRIX AUDIT", design)
    print_section("NUMERIC PREDICTOR VIF", vif)
    print_section("FULL VS REDUCED MODEL", comparison)

    print("\nLEAVE-ONE-DRIVER-OUT SENSITIVITY")
    for sector in SECTORS:
        part = lodo[lodo["sector"] == sector]

        if part.empty:
            continue

        print(f"\n{sector}")
        print("Full model beta:",
              part["full_model_beta"].iloc[0])
        print("Minimum LODO beta:",
              part["leave_one_driver_out_beta"].min())
        print("Maximum LODO beta:",
              part["leave_one_driver_out_beta"].max())
        print("LODO estimates changing sign:",
              int(
                  (
                      np.sign(part["leave_one_driver_out_beta"])
                      != np.sign(part["full_model_beta"])
                  ).sum()
              ))

    print("\nDIAGNOSTIC OUTPUTS SAVED")
    print("1. 2024_R21_yellow_exposure_by_driver.csv")
    print("2. 2024_R21_regression_design_matrix_audit.csv")
    print("3. 2024_R21_regression_numeric_vif.csv")
    print("4. 2024_R21_yellow_exposure_model_comparison.csv")
    print("5. 2024_R21_yellow_exposure_leave_one_driver_out.csv")

    print("\nDIAGNOSTICS COMPLETED")


if __name__ == "__main__":
    main()

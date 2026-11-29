
from pathlib import Path

import numpy as np
import pandas as pd
from patsy import dmatrices


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "reports/analysis/"
    "2024_R21_yellow_exposure_records.csv"
)

OUTPUT_DIR = ROOT / "reports/analysis"

SECTORS = ["S1", "S2", "S3"]

FULL_FORMULA = (
    "sector_time_seconds ~ "
    "yellow_exposure_pct + TyreLife + LapNumber + "
    "C(Driver) + C(Compound) + C(Stint)"
)

RESTRICTED_FORMULA = (
    "sector_time_seconds ~ "
    "TyreLife + LapNumber + "
    "C(Driver) + C(Compound) + C(Stint)"
)

BOOTSTRAP_REPLICATIONS = 9999
RANDOM_SEED = 20241103

# Webb's six-point distribution.
WEBB_WEIGHTS = np.array([
    -np.sqrt(1.5),
    -1.0,
    -np.sqrt(0.5),
    np.sqrt(0.5),
    1.0,
    np.sqrt(1.5),
])

YELLOW_TERM = "yellow_exposure_pct"


def cluster_covariance_se(X, residuals, bread, groups, coefficient_index):
    """
    CR1 cluster-robust standard error.

    Uses the finite-sample correction:
    G/(G-1) * (N-1)/(N-K)
    """

    n, k = X.shape
    unique_groups = np.unique(groups)
    g = len(unique_groups)

    if g <= 1 or n <= k:
        raise ValueError("Insufficient observations or clusters.")

    meat = np.zeros((k, k), dtype=float)

    for group in unique_groups:
        mask = groups == group
        score = X[mask].T @ residuals[mask]
        meat += np.outer(score, score)

    correction = (g / (g - 1)) * ((n - 1) / (n - k))

    covariance = correction * bread @ meat @ bread

    variance = covariance[coefficient_index, coefficient_index]

    if not np.isfinite(variance) or variance <= 0:
        return np.nan

    return float(np.sqrt(variance))


def prepare_model(data):
    y_full, X_full = dmatrices(
        FULL_FORMULA,
        data=data,
        return_type="dataframe",
    )

    y_null, X_null = dmatrices(
        RESTRICTED_FORMULA,
        data=data,
        return_type="dataframe",
    )

    y = y_full.iloc[:, 0].to_numpy(dtype=float)
    X = X_full.to_numpy(dtype=float)
    X0 = X_null.to_numpy(dtype=float)

    if YELLOW_TERM not in X_full.columns:
        raise ValueError("Yellow exposure term missing from model.")

    coefficient_index = list(X_full.columns).index(YELLOW_TERM)

    rank_full = np.linalg.matrix_rank(X)
    rank_null = np.linalg.matrix_rank(X0)

    if rank_full != X.shape[1]:
        raise ValueError("Full design matrix is rank deficient.")

    if rank_null != X0.shape[1]:
        raise ValueError("Restricted design matrix is rank deficient.")

    bread = np.linalg.inv(X.T @ X)
    bread_null = np.linalg.inv(X0.T @ X0)

    beta = bread @ X.T @ y
    residuals = y - X @ beta

    beta_null = bread_null @ X0.T @ y
    fitted_null = X0 @ beta_null
    residuals_null = y - fitted_null

    groups = data["Driver"].to_numpy()

    beta_hat = float(beta[coefficient_index])

    se_hat = cluster_covariance_se(
        X,
        residuals,
        bread,
        groups,
        coefficient_index,
    )

    if not np.isfinite(se_hat) or se_hat <= 0:
        raise ValueError("Invalid observed cluster-robust standard error.")

    observed_t = beta_hat / se_hat

    return {
        "y": y,
        "X": X,
        "bread": bread,
        "fitted_null": fitted_null,
        "residuals_null": residuals_null,
        "fitted_full": X @ beta,
        "residuals_full": residuals,
        "groups": groups,
        "unique_groups": np.unique(groups),
        "coefficient_index": coefficient_index,
        "beta_hat": beta_hat,
        "se_hat": se_hat,
        "observed_t": observed_t,
        "rank_full": rank_full,
        "rank_null": rank_null,
    }


def fit_bootstrap_replication(
    y_star,
    X,
    bread,
    groups,
    coefficient_index,
):
    beta_star = bread @ X.T @ y_star
    residuals_star = y_star - X @ beta_star

    se_star = cluster_covariance_se(
        X,
        residuals_star,
        bread,
        groups,
        coefficient_index,
    )

    beta_value = float(beta_star[coefficient_index])

    if not np.isfinite(se_star) or se_star <= 0:
        return beta_value, np.nan

    return beta_value, se_star


def run_wild_bootstrap(model, replications, rng):
    X = model["X"]
    bread = model["bread"]
    groups = model["groups"]
    unique_groups = model["unique_groups"]
    coefficient_index = model["coefficient_index"]

    beta_hat = model["beta_hat"]
    se_hat = model["se_hat"]
    observed_t = model["observed_t"]

    fitted_null = model["fitted_null"]
    residuals_null = model["residuals_null"]

    fitted_full = model["fitted_full"]
    residuals_full = model["residuals_full"]

    # Restricted bootstrap for the null hypothesis beta = 0.
    restricted_t_values = []

    # Unrestricted bootstrap for the studentized confidence interval.
    unrestricted_t_values = []

    group_masks = {
        group: groups == group
        for group in unique_groups
    }

    for iteration in range(replications):

        # One independent Webb multiplier per driver.
        weights = rng.choice(
            WEBB_WEIGHTS,
            size=len(unique_groups),
            replace=True,
        )

        weight_map = dict(zip(unique_groups, weights))

        observation_weights = np.array([
            weight_map[group] for group in groups
        ])

        # Restricted bootstrap: impose beta = 0.
        y_restricted = (
            fitted_null
            + residuals_null * observation_weights
        )

        beta_r, se_r = fit_bootstrap_replication(
            y_restricted,
            X,
            bread,
            groups,
            coefficient_index,
        )

        if np.isfinite(se_r):
            restricted_t_values.append(beta_r / se_r)

        # Unrestricted bootstrap: construct a t distribution
        # around the unrestricted fitted coefficient.
        y_unrestricted = (
            fitted_full
            + residuals_full * observation_weights
        )

        beta_u, se_u = fit_bootstrap_replication(
            y_unrestricted,
            X,
            bread,
            groups,
            coefficient_index,
        )

        if np.isfinite(se_u):
            unrestricted_t_values.append(
                (beta_u - beta_hat) / se_u
            )

        if (iteration + 1) % 1000 == 0:
            print(
                f"  Completed {iteration + 1:,} "
                f"/ {replications:,} replications"
            )

    restricted_t_values = np.asarray(restricted_t_values)
    unrestricted_t_values = np.asarray(unrestricted_t_values)

    if len(restricted_t_values) < replications * 0.95:
        raise RuntimeError(
            "Too many invalid restricted bootstrap replications."
        )

    if len(unrestricted_t_values) < replications * 0.95:
        raise RuntimeError(
            "Too many invalid unrestricted bootstrap replications."
        )

    # Two-sided bootstrap p-value with finite simulation correction.
    exceedances = np.sum(
        np.abs(restricted_t_values) >= abs(observed_t)
    )

    p_value = (exceedances + 1) / (
        len(restricted_t_values) + 1
    )

    # Studentized unrestricted wild-bootstrap confidence interval.
    q_low, q_high = np.quantile(
        unrestricted_t_values,
        [0.025, 0.975],
    )

    ci_low = beta_hat - q_high * se_hat
    ci_high = beta_hat - q_low * se_hat

    return {
        "restricted_bootstrap_p_value": float(p_value),
        "bootstrap_exceedances": int(exceedances),
        "valid_restricted_replications": len(restricted_t_values),
        "valid_unrestricted_replications": len(unrestricted_t_values),
        "wild_bootstrap_t_ci_lower": float(ci_low),
        "wild_bootstrap_t_ci_upper": float(ci_high),
        "restricted_bootstrap_t_2.5pct": float(
            np.quantile(restricted_t_values, 0.025)
        ),
        "restricted_bootstrap_t_97.5pct": float(
            np.quantile(restricted_t_values, 0.975)
        ),
    }


def main():
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    numeric = [
        "LapNumber",
        "TyreLife",
        "sector_time_seconds",
        "yellow_exposure_pct",
    ]

    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required).copy()

    for col in ["Driver", "Compound", "Stint", "sector"]:
        df[col] = df[col].astype(str)

    rng = np.random.default_rng(RANDOM_SEED)

    results = []

    print("WILD CLUSTER BOOTSTRAP VALIDATION")
    print("Input records:", len(df))
    print("Replications:", BOOTSTRAP_REPLICATIONS)
    print("Random seed:", RANDOM_SEED)
    print("Cluster variable: Driver")
    print("Weight distribution: Webb six-point")

    for sector in SECTORS:
        print("\n" + "=" * 70)
        print("SECTOR:", sector)
        print("=" * 70)

        data = df[df["sector"] == sector].copy()

        model = prepare_model(data)

        print("Observations:", len(data))
        print("Driver clusters:", len(model["unique_groups"]))
        print("Full model matrix rank:", model["rank_full"])
        print("Restricted model matrix rank:", model["rank_null"])
        print("Observed coefficient:", model["beta_hat"])
        print("Observed cluster-robust SE:", model["se_hat"])
        print("Observed t-statistic:", model["observed_t"])

        bootstrap = run_wild_bootstrap(
            model,
            BOOTSTRAP_REPLICATIONS,
            rng,
        )

        row = {
            "sector": sector,
            "observations": len(data),
            "driver_clusters": len(model["unique_groups"]),
            "bootstrap_replications_requested": BOOTSTRAP_REPLICATIONS,
            "random_seed": RANDOM_SEED,
            "weight_distribution": "Webb six-point",
            "coefficient_per_percentage_point": model["beta_hat"],
            "effect_per_10_percentage_points": model["beta_hat"] * 10,
            "cluster_robust_se": model["se_hat"],
            "observed_t_statistic": model["observed_t"],
            "cluster_robust_p_value_reference": float(
                2 * (
                    1 - __import__("scipy").stats.t.cdf(
                        abs(model["observed_t"]),
                        df=len(model["unique_groups"]) - 1,
                    )
                )
            ),
            "wild_bootstrap_ci_lower_per_10_points":
                bootstrap["wild_bootstrap_t_ci_lower"] * 10,
            "wild_bootstrap_ci_upper_per_10_points":
                bootstrap["wild_bootstrap_t_ci_upper"] * 10,
            **bootstrap,
        }

        results.append(row)

        print("\nWILD BOOTSTRAP RESULTS")
        print(
            "Bootstrap p-value:",
            f"{bootstrap['restricted_bootstrap_p_value']:.6f}",
        )
        print(
            "95% wild bootstrap CI per 10 points:",
            (
                f"[{bootstrap['wild_bootstrap_t_ci_lower'] * 10:.4f}, "
                f"{bootstrap['wild_bootstrap_t_ci_upper'] * 10:.4f}]"
            ),
        )

    output = pd.DataFrame(results)

    output_path = (
        OUTPUT_DIR
        / "2024_R21_yellow_exposure_wild_bootstrap.csv"
    )

    output.to_csv(output_path, index=False)

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    print(
        output[
            [
                "sector",
                "effect_per_10_percentage_points",
                "restricted_bootstrap_p_value",
                "wild_bootstrap_ci_lower_per_10_points",
                "wild_bootstrap_ci_upper_per_10_points",
            ]
        ].to_string(index=False)
    )

    print("\nSaved:", output_path)
    print("WILD CLUSTER BOOTSTRAP COMPLETED")


if __name__ == "__main__":
    main()

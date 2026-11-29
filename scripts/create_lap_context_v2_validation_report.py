
from pathlib import Path
import json
from datetime import datetime, timezone

import pandas as pd


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

V1_PATH = (
    ROOT
    / "data/processed/2024/race_context/"
    / "2024_R21_R_lap_context.csv"
)

V2_PATH = (
    ROOT
    / "data/processed/2024/race_context/"
    / "2024_R21_R_lap_context_v2.csv"
)

REPORT_DIR = ROOT / "reports/quality"

JSON_PATH = (
    REPORT_DIR / "2024_R21_R_lap_context_v2_validation.json"
)

MD_PATH = (
    REPORT_DIR / "2024_R21_R_lap_context_v2_validation.md"
)

KEYS = ["Driver", "LapNumber"]

EXPECTED_RECONSTRUCTION_KEYS = {
    ("LAW", 62.0),
    ("PER", 54.0),
}

EXPECTED_NEW_COLUMNS = {
    "Sector1SessionTime_reconstructed",
    "Sector1SessionTime_UTC_reconstructed",
    "Sector1SessionTime_reconstruction_difference_seconds",
    "Sector1SessionTime_reconstructed_flag",
    "Sector1SessionTime_reconstruction_method",
    "Sector1SessionTime_UTC_effective",
}


# ============================================================
# JSON SERIALIZATION
# ============================================================

def json_default(value):
    """
    Convert NumPy and pandas scalar values into
    standard Python values for JSON serialization.
    """

    if hasattr(value, "item"):
        return value.item()

    if pd.isna(value):
        return None

    raise TypeError(
        f"Unsupported JSON value: {type(value).__name__}"
    )


# ============================================================
# MAIN VALIDATION
# ============================================================

def main():

    print("Loading V1 and V2 datasets...")

    if not V1_PATH.exists():
        raise FileNotFoundError(
            f"V1 dataset not found: {V1_PATH}"
        )

    if not V2_PATH.exists():
        raise FileNotFoundError(
            f"V2 dataset not found: {V2_PATH}"
        )

    v1_raw = pd.read_csv(V1_PATH)
    v2_raw = pd.read_csv(V2_PATH)

    # Validate required key columns
    for column in KEYS:
        if column not in v1_raw.columns:
            raise ValueError(f"Missing V1 key column: {column}")

        if column not in v2_raw.columns:
            raise ValueError(f"Missing V2 key column: {column}")

    v1 = (
        v1_raw
        .set_index(KEYS)
        .sort_index()
    )

    v2 = (
        v2_raw
        .set_index(KEYS)
        .sort_index()
    )

    checks = {}

    # ========================================================
    # 1. RECORD AND KEY VALIDATION
    # ========================================================

    print("\nChecking records and lap keys...")

    checks["same_row_count"] = (
        len(v1) == len(v2)
    )

    checks["v1_unique_keys"] = (
        not v1.index.has_duplicates
    )

    checks["v2_unique_keys"] = (
        not v2.index.has_duplicates
    )

    checks["same_lap_keys"] = (
        set(v1.index) == set(v2.index)
    )

    # ========================================================
    # 2. COLUMN PRESERVATION
    # ========================================================

    print("Checking column preservation...")

    v1_columns = set(v1.columns)
    v2_columns = set(v2.columns)

    common_columns = sorted(
        v1_columns & v2_columns
    )

    v1_only = sorted(
        v1_columns - v2_columns
    )

    v2_only = sorted(
        v2_columns - v1_columns
    )

    checks["all_v1_columns_preserved"] = (
        len(v1_only) == 0
    )

    checks["expected_new_columns"] = (
        set(v2_only) == EXPECTED_NEW_COLUMNS
    )

    # ========================================================
    # 3. ORIGINAL COLUMN COMPARISON
    # ========================================================

    print("Comparing original columns...")

    changed_columns = {}
    changed_row_keys = set()

    for column in common_columns:

        a = v1[column]
        b = v2[column]

        different = ~(
            a.eq(b)
            | (a.isna() & b.isna())
        )

        if different.any():

            changed_columns[column] = int(
                different.sum()
            )

            changed_keys = set(
                different[different].index.tolist()
            )

            changed_row_keys.update(changed_keys)

    changed_row_keys = sorted(
        changed_row_keys
    )

    checks[
        "only_expected_sector_context_columns_changed"
    ] = all(
        column.startswith(("S1_", "S2_"))
        for column in changed_columns
    )

    checks[
        "only_two_expected_laps_changed"
    ] = (
        set(changed_row_keys)
        == EXPECTED_RECONSTRUCTION_KEYS
    )

    # ========================================================
    # 4. RECONSTRUCTION VALIDATION
    # ========================================================

    print("Checking reconstructed boundaries...")

    required_reconstruction_columns = [
        "Sector1SessionTime_reconstructed_flag",
        "Sector1SessionTime_reconstruction_difference_seconds",
        "Sector1SessionTime_reconstruction_method",
    ]

    for column in required_reconstruction_columns:
        if column not in v2.columns:
            raise ValueError(
                f"Missing reconstruction column: {column}"
            )

    flag_values = (
        v2["Sector1SessionTime_reconstructed_flag"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    flags = flag_values.isin(
        ["true", "1", "yes"]
    )

    reconstructed_keys = set(
        v2.index[flags].tolist()
    )

    checks["exactly_two_reconstructed_boundaries"] = (
        reconstructed_keys
        == EXPECTED_RECONSTRUCTION_KEYS
    )

    differences = pd.to_numeric(
        v2[
            "Sector1SessionTime_reconstruction_difference_seconds"
        ],
        errors="coerce"
    )

    reconstructed_differences = (
        differences[flags].abs()
    )

    checks[
        "reconstruction_difference_within_0_10_seconds"
    ] = (
        len(reconstructed_differences) == 2
        and reconstructed_differences.notna().all()
        and reconstructed_differences.max() <= 0.10
    )

    reconstruction_details = {}

    for key in sorted(reconstructed_keys):

        reconstruction_details[
            f"{key[0]}_Lap_{int(key[1])}"
        ] = {
            "driver": key[0],
            "lap": int(key[1]),
            "signed_difference_seconds": float(
                differences.loc[key]
            ),
            "absolute_difference_seconds": float(
                abs(differences.loc[key])
            ),
            "method": str(
                v2.loc[
                    key,
                    "Sector1SessionTime_reconstruction_method"
                ]
            ),
        }

    # ========================================================
    # 5. SECTOR COVERAGE VALIDATION
    # ========================================================

    print("Checking sector coverage...")

    coverage_summary = {}
    coverage_checks = []

    for sector in ["S1", "S2", "S3"]:

        duration_col = (
            f"{sector}_duration_seconds"
        )

        uncovered_col = (
            f"{sector}_uncovered_seconds"
        )

        if duration_col not in v2.columns:
            raise ValueError(
                f"Missing column: {duration_col}"
            )

        if uncovered_col not in v2.columns:
            raise ValueError(
                f"Missing column: {uncovered_col}"
            )

        duration = pd.to_numeric(
            v2[duration_col],
            errors="coerce"
        )

        uncovered = pd.to_numeric(
            v2[uncovered_col],
            errors="coerce"
        )

        counted_intervals = int(
            duration.notna().sum()
        )

        max_uncovered = (
            float(uncovered.abs().max())
            if uncovered.notna().any()
            else None
        )

        passed = (
            max_uncovered is not None
            and max_uncovered <= 0.01
        )

        coverage_checks.append(passed)

        coverage_summary[sector] = {
            "counted_intervals": counted_intervals,
            "maximum_absolute_uncovered_seconds": max_uncovered,
            "validation": (
                "PASS" if passed else "FAIL"
            ),
        }

    checks[
        "all_sector_coverage_checks_pass"
    ] = all(coverage_checks)

    # ========================================================
    # 6. FINAL VALIDATION
    # ========================================================

    overall_pass = all(
        checks.values()
    )

    report = {

        "report_created_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "event": "São Paulo Grand Prix",

        "season": 2024,

        "session": "Race",

        "source": (
            "FastF1 local cache and processed project datasets"
        ),

        "v1_file": str(
            V1_PATH.relative_to(ROOT)
        ),

        "v2_file": str(
            V2_PATH.relative_to(ROOT)
        ),

        "record_comparison": {

            "v1_rows": int(len(v1)),

            "v2_rows": int(len(v2)),

            "v1_duplicate_keys": int(
                v1.index.duplicated().sum()
            ),

            "v2_duplicate_keys": int(
                v2.index.duplicated().sum()
            ),

            "same_lap_keys": bool(
                checks["same_lap_keys"]
            ),
        },

        "column_comparison": {

            "v1_columns": int(
                len(v1_columns) + len(KEYS)
            ),

            "v2_columns": int(
                len(v2_columns) + len(KEYS)
            ),

            "common_columns": int(
                len(common_columns) + len(KEYS)
            ),

            "v1_only_columns": v1_only,

            "v2_only_columns": v2_only,
        },

        "changed_original_columns": changed_columns,

        "changed_lap_records": [

            {
                "driver": key[0],
                "lap_number": float(key[1]),
            }

            for key in changed_row_keys
        ],

        "reconstruction": {

            "method": "LAPSTART_PLUS_SECTOR1TIME",

            "reconstructed_boundaries": int(
                len(reconstructed_keys)
            ),

            "affected_laps": (
                reconstruction_details
            ),

            "maximum_allowed_difference_seconds": 0.10,
        },

        "sector_coverage": coverage_summary,

        "checks": {
            name: bool(value)
            for name, value in checks.items()
        },

        "overall_validation": (
            "PASS" if overall_pass else "FAIL"
        ),

        "qualification": (
            "Reconstructed S1 timestamps are estimates, "
            "not original FastF1 timing values. Validation "
            "applies to this São Paulo 2024 Race dataset and "
            "does not establish season-wide validity."
        ),
    }

    # ========================================================
    # 7. SAVE JSON REPORT
    # ========================================================

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        JSON_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            default=json_default
        )

    # ========================================================
    # 8. CREATE MARKDOWN REPORT
    # ========================================================

    lines = [

        "# São Paulo 2024 Race Context V2 Validation",

        "",

        f"**Overall validation: {report['overall_validation']}**",

        "",

        "## Dataset comparison",

        "",

        f"- V1 records: {len(v1)}",

        f"- V2 records: {len(v2)}",

        f"- V1 columns: {len(v1_columns) + len(KEYS)}",

        f"- V2 columns: {len(v2_columns) + len(KEYS)}",

        f"- V1-only columns: {len(v1_only)}",

        f"- V2-only columns: {len(v2_only)}",

        f"- V1 duplicate keys: {int(v1.index.duplicated().sum())}",

        f"- V2 duplicate keys: {int(v2.index.duplicated().sum())}",

        "",

        "## Reconstructed boundaries",

        "",

        "| Driver | Lap | Signed difference (seconds) | Method |",

        "|---|---:|---:|---|",
    ]

    for key in sorted(reconstructed_keys):

        detail = reconstruction_details[
            f"{key[0]}_Lap_{int(key[1])}"
        ]

        lines.append(

            f"| {detail['driver']} "
            f"| {detail['lap']} "
            f"| {detail['signed_difference_seconds']:.3f} "
            f"| {detail['method']} |"
        )

    lines.extend([

        "",

        "## Sector coverage",

        "",

        "| Sector | Counted intervals | Max uncovered (seconds) | Result |",

        "|---|---:|---:|---|",
    ])

    for sector, values in coverage_summary.items():

        max_value = values[
            "maximum_absolute_uncovered_seconds"
        ]

        lines.append(

            f"| {sector} "
            f"| {values['counted_intervals']} "
            f"| {max_value:.6f} "
            f"| {values['validation']} |"
        )

    lines.extend([

        "",

        "## Changed original columns",

        "",
    ])

    if changed_columns:

        for column, count in changed_columns.items():

            lines.append(
                f"- `{column}`: {count} rows"
            )

    else:

        lines.append("No original columns changed.")

    lines.extend([

        "",

        "## New V2 columns",

        "",
    ])

    for column in v2_only:

        lines.append(
            f"- `{column}`"
        )

    lines.extend([

        "",

        "## Validation checks",

        "",
    ])

    for name, passed in checks.items():

        status = (
            "PASS" if passed else "FAIL"
        )

        lines.append(
            f"- [{ 'x' if passed else ' ' }] "
            f"{name}: {status}"
        )

    lines.extend([

        "",

        "## Qualification",

        "",

        report["qualification"],

        "",

        "V1 and the original feature dataset were not modified.",

        "",
    ])

    MD_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    # ========================================================
    # 9. CONSOLE SUMMARY
    # ========================================================

    print("\n========== V2 VALIDATION REPORT ==========")

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("\nSector coverage:")

    for sector, values in coverage_summary.items():

        print(

            f"{sector}: "
            f"{values['counted_intervals']} intervals | "
            f"Maximum uncovered: "
            f"{values['maximum_absolute_uncovered_seconds']} s | "
            f"{values['validation']}"
        )

    print(
        "\nOverall validation:",
        report["overall_validation"]
    )

    print("\nGenerated reports:")

    print(
        "JSON:",
        JSON_PATH.relative_to(ROOT)
    )

    print(
        "Markdown:",
        MD_PATH.relative_to(ROOT)
    )

    if not overall_pass:

        raise SystemExit(
            "\nVALIDATION FAILED. "
            "Review the report before proceeding."
        )

    print(
        "\nV2 validation report generated successfully."
    )


if __name__ == "__main__":
    main()

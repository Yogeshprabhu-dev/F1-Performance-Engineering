"""Schema and data-quality validation for F1 datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List
import pandas as pd


REQUIRED_LAP_COLUMNS = [
    "Driver",
    "LapNumber",
    "LapTime",
]


@dataclass
class ValidationResult:
    """Structured result of a dataset validation check."""

    passed: bool
    row_count: int
    missing_columns: List[str] = field(default_factory=list)
    duplicate_count: int = 0
    invalid_lap_times: int = 0
    null_counts: dict[str, int] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


def validate_laps_dataframe(
    df: pd.DataFrame,
    required_columns: Iterable[str] = REQUIRED_LAP_COLUMNS,
) -> ValidationResult:
    """Validate a laps DataFrame without dropping or mutating records."""
    if df is None or df.empty:
        return ValidationResult(
            passed=False,
            row_count=0,
            missing_columns=list(required_columns),
            notes=["DataFrame is empty or None."],
        )

    missing = [col for col in required_columns if col not in df.columns]
    dup_subset = [c for c in ["Driver", "LapNumber"] if c in df.columns]
    duplicate_count = int(df.duplicated(subset=dup_subset).sum()) if dup_subset else 0

    invalid_lap_times = 0
    if "LapTime" in df.columns:
        if pd.api.types.is_timedelta64_dtype(df["LapTime"]):
            invalid_lap_times = int((df["LapTime"].dropna() <= pd.Timedelta(0)).sum())
        elif pd.api.types.is_numeric_dtype(df["LapTime"]):
            invalid_lap_times = int((df["LapTime"].dropna() <= 0).sum())

    null_counts = {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().any()}
    passed = len(missing) == 0 and invalid_lap_times == 0
    return ValidationResult(
        passed=passed,
        row_count=len(df),
        missing_columns=missing,
        duplicate_count=duplicate_count,
        invalid_lap_times=invalid_lap_times,
        null_counts=null_counts,
    )

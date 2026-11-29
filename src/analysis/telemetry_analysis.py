
from pathlib import Path

import numpy as np
import pandas as pd


CONTINUOUS_CHANNELS = [
    "Speed",
    "Throttle",
    "RPM"
]

DISCRETE_CHANNELS = [
    "nGear",
    "Brake",
    "DRS"
]


def load_telemetry(file_path):
    """Load and validate one driver's telemetry."""

    df = pd.read_csv(file_path)

    required = [
        "Distance",
        *CONTINUOUS_CHANNELS,
        *DISCRETE_CHANNELS
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing telemetry columns: {missing}"
        )

    df = df[required].copy()

    for column in ["Distance", *CONTINUOUS_CHANNELS]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = df.dropna(
        subset=["Distance", *CONTINUOUS_CHANNELS]
    )

    df = df.sort_values("Distance")

    # Duplicate distances must be consolidated before interpolation.
    df = df.groupby("Distance", as_index=False).first()

    if len(df) < 2:
        raise ValueError("Insufficient telemetry samples.")

    if not df["Distance"].is_monotonic_increasing:
        raise ValueError("Distance is not increasing.")

    if df["Distance"].max() <= df["Distance"].min():
        raise ValueError("Invalid distance coverage.")

    return df


def interpolate_continuous(df, grid, column):
    """Linear interpolation for continuous telemetry channels."""

    return np.interp(
        grid,
        df["Distance"].to_numpy(),
        df[column].to_numpy()
    )


def interpolate_discrete(df, grid, column):
    """Nearest-sample mapping for discrete telemetry channels."""

    distances = df["Distance"].to_numpy()
    indices = np.searchsorted(distances, grid)

    indices = np.clip(indices, 0, len(distances) - 1)

    previous = np.maximum(indices - 1, 0)

    use_previous = (
        np.abs(grid - distances[previous])
        <= np.abs(grid - distances[indices])
    )

    indices[use_previous] = previous[use_previous]

    return df[column].to_numpy()[indices]


def build_driver_comparison(ver_file, lec_file):
    """Align two drivers on their common track-distance range."""

    ver = load_telemetry(ver_file)
    lec = load_telemetry(lec_file)

    common_start = max(
        ver["Distance"].min(),
        lec["Distance"].min()
    )

    common_end = min(
        ver["Distance"].max(),
        lec["Distance"].max()
    )

    if common_end <= common_start:
        raise ValueError("No overlapping distance range.")

    # Use the coarser driver's median sampling interval.
    ver_step = ver["Distance"].diff().median()
    lec_step = lec["Distance"].diff().median()

    grid_step = max(ver_step, lec_step)

    if not np.isfinite(grid_step) or grid_step <= 0:
        raise ValueError("Invalid telemetry sampling interval.")

    grid = np.arange(
        common_start,
        common_end,
        grid_step
    )

    if len(grid) < 2:
        raise ValueError("Insufficient common distance points.")

    comparison = pd.DataFrame({
        "Distance": grid
    })

    for column in CONTINUOUS_CHANNELS:
        comparison[f"VER_{column}"] = interpolate_continuous(
            ver, grid, column
        )

        comparison[f"LEC_{column}"] = interpolate_continuous(
            lec, grid, column
        )

        comparison[f"Delta_{column}"] = (
            comparison[f"VER_{column}"]
            - comparison[f"LEC_{column}"]
        )

    for column in DISCRETE_CHANNELS:
        comparison[f"VER_{column}"] = interpolate_discrete(
            ver, grid, column
        )

        comparison[f"LEC_{column}"] = interpolate_discrete(
            lec, grid, column
        )

    return comparison


def create_comparison_summary(comparison):
    """Generate basic descriptive statistics."""

    summary = {
        "common_distance_start_m": float(
            comparison["Distance"].min()
        ),
        "common_distance_end_m": float(
            comparison["Distance"].max()
        ),
        "comparison_points": int(len(comparison)),
        "delta_convention": "VER minus LEC",
        "channels": {}
    }

    for column in CONTINUOUS_CHANNELS:
        delta = comparison[f"Delta_{column}"]

        summary["channels"][column] = {
            "mean_delta": float(delta.mean()),
            "minimum_delta": float(delta.min()),
            "maximum_delta": float(delta.max())
        }

    summary["brake_active_points"] = {
        "VER": int(comparison["VER_Brake"].astype(bool).sum()),
        "LEC": int(comparison["LEC_Brake"].astype(bool).sum())
    }

    return summary

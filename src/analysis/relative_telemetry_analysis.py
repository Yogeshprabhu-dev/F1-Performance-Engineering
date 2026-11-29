
import numpy as np
import pandas as pd


CONTINUOUS = ["Speed", "Throttle", "RPM"]
DISCRETE = ["nGear", "Brake", "DRS"]


def load_driver_data(file_path):
    df = pd.read_csv(file_path)

    required = ["Distance"] + CONTINUOUS + DISCRETE

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required].copy()

    for col in ["Distance"] + CONTINUOUS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Distance"] + CONTINUOUS)
    df = df.sort_values("Distance")
    df = df.groupby("Distance", as_index=False).first()

    distance_span = df["Distance"].max() - df["Distance"].min()

    if distance_span <= 0:
        raise ValueError("Invalid distance span.")

    df["Progress"] = (
        (df["Distance"] - df["Distance"].min())
        / distance_span
    )

    return df


def interpolate_continuous(df, grid, column):
    return np.interp(
        grid,
        df["Progress"].to_numpy(),
        df[column].to_numpy()
    )


def interpolate_discrete(df, grid, column):
    progress = df["Progress"].to_numpy()

    indices = np.searchsorted(progress, grid)
    indices = np.clip(indices, 0, len(progress) - 1)

    previous = np.maximum(indices - 1, 0)

    use_previous = (
        np.abs(grid - progress[previous])
        <= np.abs(grid - progress[indices])
    )

    indices[use_previous] = previous[use_previous]

    return df[column].to_numpy()[indices]


def build_relative_comparison(ver_file, lec_file, points=1001):
    ver = load_driver_data(ver_file)
    lec = load_driver_data(lec_file)

    grid = np.linspace(0, 1, points)

    comparison = pd.DataFrame({
        "Progress": grid,
        "ProgressPercent": grid * 100
    })

    for driver, df in [("VER", ver), ("LEC", lec)]:

        comparison[f"{driver}_Distance_m"] = (
            interpolate_continuous(df, grid, "Distance")
        )

        for channel in CONTINUOUS:
            comparison[f"{driver}_{channel}"] = (
                interpolate_continuous(df, grid, channel)
            )

        for channel in DISCRETE:
            comparison[f"{driver}_{channel}"] = (
                interpolate_discrete(df, grid, channel)
            )

    for channel in CONTINUOUS:
        comparison[f"Delta_{channel}"] = (
            comparison[f"VER_{channel}"]
            - comparison[f"LEC_{channel}"]
        )

    comparison["Delta_Distance_m"] = (
        comparison["VER_Distance_m"]
        - comparison["LEC_Distance_m"]
    )

    metadata = {
        "alignment_method": "independently normalized observed lap distance",
        "comparison_points": points,
        "progress_start": 0.0,
        "progress_end": 1.0,
        "ver_distance_span_m": float(
            ver["Distance"].max() - ver["Distance"].min()
        ),
        "lec_distance_span_m": float(
            lec["Distance"].max() - lec["Distance"].min()
        ),
        "warning": (
            "Normalized progress is not absolute physical track position. "
            "Use position coordinates for precise corner mapping."
        )
    }

    return comparison, metadata

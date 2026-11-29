
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from src.utils.file_manager import ROOT
from src.utils.logger import setup_logger


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

YEAR = 2024
EVENT = "Bahrain Grand Prix"

DRIVERS = ["VER", "LEC"]

DRIVER_NAMES = {
    "VER": "Max Verstappen",
    "LEC": "Charles Leclerc"
}

DRIVER_COLORS = {
    "VER": "royalblue",
    "LEC": "darkorange"
}

# FastF1 position coordinates are in tenths of a metre.
COORDINATE_SCALE = 10.0


INPUT_DIR = (
    ROOT / "data" / "processed" / "2024"
    / "01_Bahrain_Grand_Prix"
    / "Qualifying" / "position_telemetry"
)

OUTPUT_DIR = (
    ROOT / "reports" / "track_maps"
    / "bahrain_2024"
)


# ============================================================
# LOAD AND VALIDATE POSITION TELEMETRY
# ============================================================

def load_driver_position(driver):

    file_path = INPUT_DIR / f"{driver}_merged_telemetry.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Telemetry file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = [
        "X",
        "Y",
        "Z",
        "Speed",
        "Throttle",
        "Brake"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{driver}: Missing columns {missing_columns}"
        )

    original_rows = len(df)

    # Convert numeric columns.
    numeric_columns = [
        "X",
        "Y",
        "Z",
        "Speed",
        "Throttle"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Validate coordinate and speed availability.
    df = df.dropna(
        subset=["X", "Y", "Speed"]
    ).copy()

    # Sort using telemetry timestamps.
    if "Date" in df.columns:

        timestamps = pd.to_datetime(
            df["Date"],
            errors="coerce",
            utc=True
        )

        if timestamps.notna().sum() >= 2:
            df["_order"] = timestamps
        else:
            df["_order"] = pd.to_timedelta(
                df["Time"],
                errors="coerce"
            )

    elif "Time" in df.columns:

        df["_order"] = pd.to_timedelta(
            df["Time"],
            errors="coerce"
        )

    else:
        raise ValueError(
            f"{driver}: No usable timestamp column found"
        )

    df = df.dropna(subset=["_order"])

    df = df.sort_values(
        "_order"
    ).reset_index(drop=True)

    # Record track status.
    status_counts = {}

    if "Status" in df.columns:

        status_counts = {
            str(key): int(value)
            for key, value in df["Status"].value_counts(
                dropna=False
            ).items()
        }

        on_track = (
            df["Status"]
            .astype(str)
            .str.lower()
            .eq("ontrack")
        )

        if on_track.any():
            df = df.loc[on_track].copy()

    if len(df) < 50:
        raise ValueError(
            f"{driver}: Insufficient valid position samples"
        )

    # Convert coordinates into metres.
    df["X_m"] = df["X"] / COORDINATE_SCALE
    df["Y_m"] = df["Y"] / COORDINATE_SCALE
    df["Z_m"] = df["Z"] / COORDINATE_SCALE

    x = df["X_m"].to_numpy()
    y = df["Y_m"].to_numpy()

    # Calculate distance between consecutive position samples.
    segment_lengths = np.hypot(
        np.diff(x),
        np.diff(y)
    )

    report = {
        "driver": driver,
        "driver_name": DRIVER_NAMES[driver],

        "original_samples": int(original_rows),
        "valid_samples": int(len(df)),

        "missing_coordinate_samples": int(
            original_rows - len(df)
        ),

        "status_distribution": status_counts,

        "x_min_m": float(x.min()),
        "x_max_m": float(x.max()),

        "y_min_m": float(y.min()),
        "y_max_m": float(y.max()),

        "speed_min_kmh": float(
            df["Speed"].min()
        ),

        "speed_max_kmh": float(
            df["Speed"].max()
        ),

        "median_position_step_m": float(
            np.median(segment_lengths)
        ),

        "maximum_position_step_m": float(
            np.max(segment_lengths)
        ),

        "first_sample": {
            "x_m": float(x[0]),
            "y_m": float(y[0])
        },

        "last_sample": {
            "x_m": float(x[-1]),
            "y_m": float(y[-1])
        },

        "distance_monotonic": bool(
            np.all(segment_lengths >= 0)
        )
    }

    return df, report


# ============================================================
# COMMON TRACK MAP LIMITS
# ============================================================

def calculate_track_limits(data):

    all_x = np.concatenate([
        data[driver]["X_m"].to_numpy()
        for driver in DRIVERS
    ])

    all_y = np.concatenate([
        data[driver]["Y_m"].to_numpy()
        for driver in DRIVERS
    ])

    x_range = all_x.max() - all_x.min()
    y_range = all_y.max() - all_y.min()

    x_margin = x_range * 0.05
    y_margin = y_range * 0.05

    return {
        "x_min": all_x.min() - x_margin,
        "x_max": all_x.max() + x_margin,
        "y_min": all_y.min() - y_margin,
        "y_max": all_y.max() + y_margin
    }


# ============================================================
# PLOT 1: DRIVER RACING LINE OVERLAY
# ============================================================

def plot_racing_line_overlay(data, limits):

    fig, ax = plt.subplots(
        figsize=(13, 11),
        constrained_layout=True
    )

    for driver in DRIVERS:

        df = data[driver]

        ax.plot(
            df["X_m"],
            df["Y_m"],
            linewidth=2.2,
            color=DRIVER_COLORS[driver],
            label=DRIVER_NAMES[driver],
            alpha=0.9
        )

        # First recorded position.
        ax.scatter(
            df["X_m"].iloc[0],
            df["Y_m"].iloc[0],
            color=DRIVER_COLORS[driver],
            marker="o",
            s=75,
            zorder=5,
            label=f"{driver} first sample"
        )

        # Last recorded position.
        ax.scatter(
            df["X_m"].iloc[-1],
            df["Y_m"].iloc[-1],
            color=DRIVER_COLORS[driver],
            edgecolors="black",
            marker="x",
            s=75,
            zorder=5,
            label=f"{driver} last sample"
        )

    ax.set_xlim(
        limits["x_min"],
        limits["x_max"]
    )

    ax.set_ylim(
        limits["y_min"],
        limits["y_max"]
    )

    ax.set_aspect(
        "equal",
        adjustable="box"
    )

    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")

    ax.set_title(
        f"{EVENT} {YEAR}\n"
        "Qualifying Racing Line Comparison",
        fontsize=15
    )

    ax.grid(
        True,
        alpha=0.25
    )

    ax.legend(
        loc="best",
        fontsize=9
    )

    output_file = (
        OUTPUT_DIR
        / "01_bahrain_racing_line_overlay.png"
    )

    fig.savefig(
        output_file,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    return output_file


# ============================================================
# PLOT 2: SPEED-COLOURED DRIVER TRACK MAPS
# ============================================================

def plot_speed_coloured_tracks(data, limits):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(18, 10),
        constrained_layout=True
    )

    speed_min = min(
        data[driver]["Speed"].min()
        for driver in DRIVERS
    )

    speed_max = max(
        data[driver]["Speed"].max()
        for driver in DRIVERS
    )

    norm = Normalize(
        vmin=speed_min,
        vmax=speed_max
    )

    line = None

    for ax, driver in zip(axes, DRIVERS):

        df = data[driver]

        points = np.column_stack([
            df["X_m"].to_numpy(),
            df["Y_m"].to_numpy()
        ])

        segments = np.stack([
            points[:-1],
            points[1:]
        ], axis=1)

        speed = df["Speed"].to_numpy()

        segment_speed = (
            speed[:-1] + speed[1:]
        ) / 2

        line = LineCollection(
            segments,
            cmap="turbo",
            norm=norm,
            linewidth=3.2
        )

        line.set_array(segment_speed)

        ax.add_collection(line)

        ax.set_xlim(
            limits["x_min"],
            limits["x_max"]
        )

        ax.set_ylim(
            limits["y_min"],
            limits["y_max"]
        )

        ax.set_aspect(
            "equal",
            adjustable="box"
        )

        ax.set_xlabel("X Position (m)")
        ax.set_ylabel("Y Position (m)")

        ax.set_title(
            f"{DRIVER_NAMES[driver]} ({driver})"
        )

        ax.grid(
            True,
            alpha=0.2
        )

    colorbar = fig.colorbar(
        line,
        ax=axes,
        shrink=0.8
    )

    colorbar.set_label(
        "Vehicle Speed (km/h)"
    )

    fig.suptitle(
        f"{EVENT} {YEAR}\n"
        "Speed Distribution Along Racing Lines",
        fontsize=16
    )

    output_file = (
        OUTPUT_DIR
        / "02_bahrain_speed_coloured_tracks.png"
    )

    fig.savefig(
        output_file,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    return output_file


# ============================================================
# PLOT 3: POSITION DIFFERENCE BETWEEN DRIVERS
# ============================================================

def plot_position_difference(data, limits):

    ver = data["VER"]
    lec = data["LEC"]

    fig, ax = plt.subplots(
        figsize=(13, 11),
        constrained_layout=True
    )

    ax.plot(
        ver["X_m"],
        ver["Y_m"],
        color="royalblue",
        linewidth=2,
        label="Verstappen"
    )

    ax.plot(
        lec["X_m"],
        lec["Y_m"],
        color="darkorange",
        linewidth=2,
        label="Leclerc"
    )

    ax.set_xlim(
        limits["x_min"],
        limits["x_max"]
    )

    ax.set_ylim(
        limits["y_min"],
        limits["y_max"]
    )

    ax.set_aspect(
        "equal",
        adjustable="box"
    )

    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")

    ax.set_title(
        "Bahrain 2024\n"
        "Driver Position Telemetry Overlay"
    )

    ax.legend()
    ax.grid(alpha=0.25)

    output_file = (
        OUTPUT_DIR
        / "03_bahrain_position_comparison.png"
    )

    fig.savefig(
        output_file,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    return output_file


# ============================================================
# SAVE QUALITY REPORT
# ============================================================

def save_quality_report(reports):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "project": "F1 Performance Engineering",
        "season": YEAR,
        "event": EVENT,
        "session": "Qualifying",
        "coordinate_unit": "metres",
        "coordinate_conversion_factor": COORDINATE_SCALE,
        "drivers": reports
    }

    report_file = (
        OUTPUT_DIR
        / "track_map_quality_report.json"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    return report_file


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    logger = setup_logger(
        "bahrain_track_map"
    )

    logger.info(
        "Starting Bahrain circuit reconstruction"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data = {}
    reports = {}

    # Load both drivers.
    for driver in DRIVERS:

        logger.info(
            "Loading %s position telemetry",
            driver
        )

        data[driver], reports[driver] = (
            load_driver_position(driver)
        )

    # Calculate shared track limits.
    limits = calculate_track_limits(data)

    # Generate plots.
    logger.info(
        "Generating racing line overlay"
    )

    overlay_file = plot_racing_line_overlay(
        data,
        limits
    )

    logger.info(
        "Generating speed-coloured track maps"
    )

    speed_file = plot_speed_coloured_tracks(
        data,
        limits
    )

    logger.info(
        "Generating position comparison map"
    )

    position_file = plot_position_difference(
        data,
        limits
    )

    # Save quality report.
    report_file = save_quality_report(
        reports
    )

    # Print summary.
    print(
        "\n========== BAHRAIN TRACK MAP SUMMARY ==========\n"
    )

    for driver in DRIVERS:

        print(
            f"\n{DRIVER_NAMES[driver]} ({driver})"
        )

        for key, value in reports[driver].items():

            print(
                f"{key}: {value}"
            )

    print(
        "\n========== GENERATED FILES ==========\n"
    )

    for file in [
        overlay_file,
        speed_file,
        position_file,
        report_file
    ]:

        print(file)

    logger.info(
        "Bahrain circuit reconstruction completed successfully"
    )


if __name__ == "__main__":
    main()

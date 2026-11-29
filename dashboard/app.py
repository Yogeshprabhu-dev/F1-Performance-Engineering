from pathlib import Path

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SESSION_DIR = (
    ROOT
    / "data"
    / "processed"
    / "2024"
    / "01_Bahrain_Grand_Prix"
    / "Qualifying"
)

TELEMETRY_DIR = SESSION_DIR / "position_telemetry"
CORNER_DIR = SESSION_DIR / "corner_detection"

st.set_page_config(
    page_title="F1 Performance Engineering",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

@st.cache_data
def load_csv(path_string):
    path = Path(path_string)
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_telemetry(path_string):
    df = pd.read_csv(path_string)

    df["Distance"] = pd.to_numeric(df["Distance"], errors="coerce")
    df["Speed"] = pd.to_numeric(df["Speed"], errors="coerce")
    df["Throttle"] = pd.to_numeric(df["Throttle"], errors="coerce")
    df["nGear"] = pd.to_numeric(df["nGear"], errors="coerce")

    df["Brake"] = (
        df["Brake"]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
        .astype(int)
    )

    df = df.dropna(subset=["Distance", "Speed"])
    df = df.sort_values("Distance")

    return df


@st.cache_data
def load_all_data():
    data = {}

    for driver in ["VER", "LEC"]:
        path = TELEMETRY_DIR / f"{driver}_merged_telemetry.csv"
        if path.exists():
            data[driver] = load_telemetry(str(path))

    filenames = {
        "phases": "corner_phase_metrics.csv",
        "throttle": "throttle_pickup_detection_v2.csv",
        "comparison": "driver_corner_performance_comparison.csv",
        "segments": "corner_segment_time_comparison.csv",
        "braking": "braking_zone_corner_matches.csv",
    }

    for key, filename in filenames.items():
        data[key] = load_csv(str(CORNER_DIR / filename))

    return data


data = load_all_data()

if not data.get("VER") is not None or not data.get("LEC") is not None:
    st.error(
        "Telemetry files are missing. Check the position_telemetry folder."
    )
    st.stop()


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

st.sidebar.title("🏎️ F1 Performance Lab")
st.sidebar.caption("Formula 1 Performance Engineering")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Telemetry Analysis",
        "Distance Alignment",
        "Track Map",
        "Driver Comparison",
        "Corner Analysis",
        "Corner Insights",
        "Segment Timing",
    ],
)

st.sidebar.divider()

st.sidebar.markdown("**SESSION INFORMATION**")
st.sidebar.write("Season: 2024")
st.sidebar.write("Grand Prix: Bahrain")
st.sidebar.write("Session: Qualifying")
st.sidebar.write("Drivers: VER / LEC")

st.sidebar.divider()
st.sidebar.caption("Data source: FastF1")


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.title("F1 Performance Engineering")
st.markdown(
    "### Bahrain Grand Prix 2024 | Qualifying Analysis"
)
st.caption(
    "Telemetry, driver comparison, corner-event analysis "
    "and segment timing."
)

st.divider()


# ---------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------

if page == "Overview":

    st.subheader("Session Overview")

    ver = data["VER"]
    lec = data["LEC"]
    comparison = data["comparison"]
    segments = data["segments"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("VER telemetry samples", f"{len(ver):,}")
    col2.metric("LEC telemetry samples", f"{len(lec):,}")
    col3.metric(
        "VER maximum speed",
        f"{ver['Speed'].max():.1f} km/h"
    )
    col4.metric(
        "LEC maximum speed",
        f"{lec['Speed'].max():.1f} km/h"
    )

    st.divider()

    st.subheader("Qualifying Lap Reference")

    q1, q2 = st.columns(2)

    with q1:
        st.metric("Max Verstappen", "1:29.179", "VER")

    with q2:
        st.metric("Charles Leclerc", "1:29.407", "LEC")

    st.caption(
        "Reference lap times from the collected Bahrain 2024 "
        "Qualifying dataset."
    )

    st.divider()

    st.subheader("Telemetry Distance Coverage")

    distance_fig = go.Figure()

    distance_fig.add_trace(
        go.Scatter(
            x=ver["Distance"],
            y=ver["Speed"],
            name="VER",
            mode="lines",
        )
    )

    distance_fig.add_trace(
        go.Scatter(
            x=lec["Distance"],
            y=lec["Speed"],
            name="LEC",
            mode="lines",
        )
    )

    distance_fig.update_layout(
        xaxis_title="Distance (m)",
        yaxis_title="Speed (km/h)",
        hovermode="x unified",
        height=420,
    )

    st.plotly_chart(distance_fig, use_container_width=True)

    st.divider()

    st.subheader("Analysis Coverage")

    coverage = pd.DataFrame(
        {
            "Analysis": [
                "Merged telemetry",
                "Corner phase metrics",
                "Throttle pickup detection",
                "Driver corner comparison",
                "Corner segment timing",
                "Braking zone matching",
            ],
            "Records": [
                len(ver) + len(lec),
                len(data["phases"]) if data["phases"] is not None else 0,
                len(data["throttle"]) if data["throttle"] is not None else 0,
                len(comparison) if comparison is not None else 0,
                len(segments) if segments is not None else 0,
                len(data["braking"]) if data["braking"] is not None else 0,
            ],
        }
    )

    st.dataframe(coverage, hide_index=True, use_container_width=True)


# ---------------------------------------------------------
# TELEMETRY ANALYSIS
# ---------------------------------------------------------

elif page == "Telemetry Analysis":

    st.subheader("Driver Telemetry Comparison")

    selected_drivers = st.multiselect(
        "Select drivers",
        ["VER", "LEC"],
        default=["VER", "LEC"],
    )

    if not selected_drivers:
        st.info("Select at least one driver.")
        st.stop()

    max_distance = min(
        data[driver]["Distance"].max()
        for driver in selected_drivers
    )

    distance_range = st.slider(
        "Distance range (metres)",
        min_value=0,
        max_value=int(max_distance),
        value=(0, int(max_distance)),
        step=50,
    )

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "Speed (km/h)",
            "Throttle (%)",
            "Brake (0 = Off, 1 = On)",
            "Gear",
        ),
    )

    for driver in selected_drivers:

        df = data[driver]

        df = df[
            (df["Distance"] >= distance_range[0])
            & (df["Distance"] <= distance_range[1])
        ]

        fig.add_trace(
            go.Scatter(
                x=df["Distance"],
                y=df["Speed"],
                name=f"{driver} Speed",
                mode="lines",
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=df["Distance"],
                y=df["Throttle"],
                name=f"{driver} Throttle",
                mode="lines",
            ),
            row=2,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=df["Distance"],
                y=df["Brake"],
                name=f"{driver} Brake",
                mode="lines",
            ),
            row=3,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=df["Distance"],
                y=df["nGear"],
                name=f"{driver} Gear",
                mode="lines",
                line_shape="hv",
            ),
            row=4,
            col=1,
        )

    fig.update_xaxes(title_text="Distance (m)", row=4, col=1)

    fig.update_layout(
        height=950,
        hovermode="x unified",
        legend_title="Telemetry",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Telemetry Statistics")

    stats = []

    for driver in selected_drivers:
        df = data[driver]

        stats.append(
            {
                "Driver": driver,
                "Samples": len(df),
                "Maximum Speed (km/h)": round(df["Speed"].max(), 2),
                "Average Speed (km/h)": round(df["Speed"].mean(), 2),
                "Average Throttle (%)": round(df["Throttle"].mean(), 2),
                "Maximum Gear": int(df["nGear"].max()),
            }
        )

    st.dataframe(
        pd.DataFrame(stats),
        hide_index=True,
        use_container_width=True,
    )


# ---------------------------------------------------------
# BAHRAIN INTERACTIVE TRACK MAP
# ---------------------------------------------------------

elif page == "Track Map":

    st.subheader("Bahrain International Circuit")
    st.caption(
        "2024 Bahrain Grand Prix Qualifying | "
        "VER vs LEC racing-line comparison"
    )

    corner_path = (
        ROOT
        / "data"
        / "external"
        / "circuits"
        / "bahrain_2024_corners_with_distance.csv"
    )

    if not corner_path.exists():
        st.error(f"Corner marker file not found: {corner_path}")
        st.stop()

    corners = pd.read_csv(corner_path)

    required_corner_columns = ["X", "Y", "Number", "Distance"]
    required_telemetry_columns = ["X", "Y", "Distance", "Speed"]

    missing_corner = [
        col for col in required_corner_columns
        if col not in corners.columns
    ]

    if missing_corner:
        st.error(f"Missing corner columns: {missing_corner}")
        st.stop()

    # Coordinate conversion: decimetres to metres.
    corners["X_m"] = corners["X"] / 10.0
    corners["Y_m"] = corners["Y"] / 10.0

    for driver in ["VER", "LEC"]:
        missing = [
            col for col in required_telemetry_columns
            if col not in data[driver].columns
        ]

        if missing:
            st.error(f"{driver} telemetry missing columns: {missing}")
            st.stop()

    selected_drivers = st.multiselect(
        "Select drivers",
        ["VER", "LEC"],
        default=["VER", "LEC"],
        key="track_map_drivers",
    )

    colour_mode = st.radio(
        "Racing-line display",
        ["Speed", "Driver"],
        horizontal=True,
    )

    show_corners = st.checkbox(
        "Show all 15 corner markers",
        value=True,
    )

    fig = go.Figure()

    # Racing lines.
    for driver in selected_drivers:

        df = data[driver].copy()

        df = df.dropna(
            subset=["X", "Y", "Distance", "Speed"]
        ).sort_values("Distance")

        df["X_m"] = df["X"] / 10.0
        df["Y_m"] = df["Y"] / 10.0

        # Base racing line.
        fig.add_trace(
            go.Scatter(
                x=df["X_m"],
                y=df["Y_m"],
                mode="lines",
                name=f"{driver} racing line",
                line=dict(
                    width=2,
                    color="#58A6FF" if driver == "VER" else "#FF3DAD",
                ),
                hoverinfo="skip",
            )
        )

        if colour_mode == "Speed":

            fig.add_trace(
                go.Scattergl(
                    x=df["X_m"],
                    y=df["Y_m"],
                    mode="markers",
                    name=f"{driver} speed",
                    marker=dict(
                        size=5,
                        color=df["Speed"],
                        colorscale="Turbo",
                        cmin=0,
                        cmax=350,
                        showscale=(driver == selected_drivers[0]),
                        colorbar=dict(
                            title="Speed<br>km/h",
                            x=1.02,
                        ) if driver == selected_drivers[0] else None,
                    ),
                    customdata=df[
                        ["Distance", "Speed", "Throttle", "nGear"]
                    ].to_numpy(),
                    hovertemplate=(
                        f"<b>{driver}</b><br>"
                        "Distance: %{customdata[0]:.1f} m<br>"
                        "Speed: %{customdata[1]:.1f} km/h<br>"
                        "Throttle: %{customdata[2]:.1f}%<br>"
                        "Gear: %{customdata[3]}<extra></extra>"
                    ),
                )
            )

    # Corner markers.
    if show_corners:

        fig.add_trace(
            go.Scatter(
                x=corners["X_m"],
                y=corners["Y_m"],
                mode="markers+text",
                name="Corner markers",
                text=[
                    f"T{int(number)}"
                    for number in corners["Number"]
                ],
                textposition="top center",
                marker=dict(
                    size=11,
                    color="#FFFFFF",
                    symbol="circle",
                    line=dict(
                        color="#FF4B4B",
                        width=2,
                    ),
                ),
                customdata=corners[
                    ["Number", "Distance"]
                ].to_numpy(),
                hovertemplate=(
                    "<b>Turn %{customdata[0]}</b><br>"
                    "Corner distance: %{customdata[1]:.1f} m"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Bahrain GP 2024 — Racing Line",
        height=750,
        hovermode="closest",
        xaxis=dict(
            title="X position (m)",
            showgrid=False,
            zeroline=False,
        ),
        yaxis=dict(
            title="Y position (m)",
            showgrid=False,
            zeroline=False,
            scaleanchor="x",
            scaleratio=1,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        margin=dict(l=20, r=100, t=80, b=20),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.divider()

    st.subheader("Corner Marker Reference")

    corner_table = corners[
        ["Number", "X_m", "Y_m", "Distance"]
    ].copy()

    corner_table.columns = [
        "Corner",
        "X (m)",
        "Y (m)",
        "Distance (m)",
    ]

    st.dataframe(
        corner_table.sort_values("Corner"),
        hide_index=True,
        use_container_width=True,
    )

    st.info(
        "The map displays recorded position telemetry and FastF1 "
        "corner markers. The corner markers identify circuit locations; "
        "they do not necessarily represent the exact apex of each driver's "
        "racing line."
    )

# ---------------------------------------------------------
# DISTANCE-ALIGNED TELEMETRY
# ---------------------------------------------------------

elif page == "Distance Alignment":

    st.subheader("Distance-Aligned Driver Comparison")

    st.markdown(
        "Both drivers are compared on a common circuit-distance grid. "
        "Speed and throttle are interpolated; brake and gear use the "
        "nearest recorded telemetry sample."
    )

    ver = data["VER"]
    lec = data["LEC"]

    # Restrict comparison to the distance covered by both drivers.
    common_start = max(
        ver["Distance"].min(),
        lec["Distance"].min(),
    )

    common_end = min(
        ver["Distance"].max(),
        lec["Distance"].max(),
    )

    grid_step = st.selectbox(
        "Distance interval",
        [1, 2, 5, 10, 20],
        index=2,
        format_func=lambda x: f"{x} metres",
    )

    distance_grid = np.arange(
        common_start,
        common_end,
        grid_step,
    )

    def align_driver(df, driver_name, grid):

        source = (
            df[
                ["Distance", "Speed", "Throttle", "Brake", "nGear"]
            ]
            .dropna(subset=["Distance", "Speed"])
            .sort_values("Distance")
            .drop_duplicates(subset=["Distance"])
        )

        x = source["Distance"].to_numpy()

        aligned = pd.DataFrame({
            "Distance": grid,
            "Driver": driver_name,
        })

        # Continuous telemetry channels.
        for column in ["Speed", "Throttle"]:

            values = pd.to_numeric(
                source[column],
                errors="coerce",
            )

            valid = values.notna().to_numpy()

            aligned[column] = np.interp(
                grid,
                x[valid],
                values.to_numpy()[valid],
            )

        # Nearest recorded sample for discrete channels.
        right = np.searchsorted(x, grid)
        right = np.clip(right, 0, len(x) - 1)

        left = np.clip(right - 1, 0, len(x) - 1)

        use_right = (
            np.abs(x[right] - grid)
            < np.abs(x[left] - grid)
        )

        nearest = np.where(use_right, right, left)

        aligned["Brake"] = (
            source["Brake"].to_numpy()[nearest].astype(int)
        )

        aligned["nGear"] = (
            source["nGear"].to_numpy()[nearest]
        )

        return aligned

    ver_aligned = align_driver(ver, "VER", distance_grid)
    lec_aligned = align_driver(lec, "LEC", distance_grid)

    aligned_data = pd.concat(
        [ver_aligned, lec_aligned],
        ignore_index=True,
    )

    # Distance range information.
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Common distance start",
        f"{common_start:.1f} m",
    )

    col2.metric(
        "Common distance end",
        f"{common_end:.1f} m",
    )

    col3.metric(
        "Aligned comparison points",
        f"{len(distance_grid):,}",
    )

    st.divider()

    # Interactive telemetry charts.
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=[
            "Speed (km/h)",
            "Throttle (%)",
            "Brake (0 = Off, 1 = On)",
            "Gear",
        ],
    )

    for driver, frame in [
        ("VER", ver_aligned),
        ("LEC", lec_aligned),
    ]:

        fig.add_trace(
            go.Scatter(
                x=frame["Distance"],
                y=frame["Speed"],
                name=f"{driver} Speed",
                mode="lines",
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=frame["Distance"],
                y=frame["Throttle"],
                name=f"{driver} Throttle",
                mode="lines",
            ),
            row=2,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=frame["Distance"],
                y=frame["Brake"],
                name=f"{driver} Brake",
                mode="lines",
                line_shape="hv",
            ),
            row=3,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=frame["Distance"],
                y=frame["nGear"],
                name=f"{driver} Gear",
                mode="lines",
                line_shape="hv",
            ),
            row=4,
            col=1,
        )

    fig.update_xaxes(
        title_text="Circuit distance (m)",
        row=4,
        col=1,
    )

    fig.update_layout(
        height=950,
        hovermode="x unified",
        legend_title="Driver telemetry",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.divider()

    # Direct speed difference at common distance points.
    speed_difference = pd.DataFrame({
        "Distance": distance_grid,
        "VER_speed": ver_aligned["Speed"].to_numpy(),
        "LEC_speed": lec_aligned["Speed"].to_numpy(),
    })

    speed_difference["VER_minus_LEC"] = (
        speed_difference["VER_speed"]
        - speed_difference["LEC_speed"]
    )

    st.subheader("Speed Difference")

    delta_fig = go.Figure()

    delta_fig.add_trace(
        go.Scatter(
            x=speed_difference["Distance"],
            y=speed_difference["VER_minus_LEC"],
            mode="lines",
            name="VER minus LEC",
        )
    )

    delta_fig.add_hline(
        y=0,
        line_dash="dash",
    )

    delta_fig.update_layout(
        height=350,
        xaxis_title="Circuit distance (m)",
        yaxis_title="Speed difference (km/h)",
        hovermode="x unified",
    )

    st.plotly_chart(
        delta_fig,
        use_container_width=True,
    )

    st.info(
        "Interpretation: positive speed difference means VER is faster "
        "at that distance; negative means LEC is faster. These are "
        "distance-aligned telemetry estimates, not lap-time differences."
    )

    with st.expander("Inspect aligned data"):

        st.dataframe(
            aligned_data,
            hide_index=True,
            use_container_width=True,
        )

# ---------------------------------------------------------
# DRIVER COMPARISON
# ---------------------------------------------------------

elif page == "Driver Comparison":

    st.subheader("VER vs LEC")

    comparison = data["comparison"]

    if comparison is None:
        st.error("Driver comparison dataset not found.")
        st.stop()

    st.markdown(
        "The following metrics compare the detected corner events "
        "in the selected qualifying laps."
    )

    metric = st.selectbox(
        "Choose performance metric",
        [
            "Apex_candidate_speed_kmh",
            "Entry_speed_kmh",
            "Throttle_at_apex_pct",
            "Speed_50m_after_apex_kmh",
            "Speed_100m_after_apex_kmh",
        ],
        format_func=lambda x: x.replace("_", " "),
    )

    lec_col = f"{metric}_LEC"
    ver_col = f"{metric}_VER"

    if lec_col in comparison.columns and ver_col in comparison.columns:

        chart_data = comparison[
            ["Corner", lec_col, ver_col]
        ].melt(
            id_vars="Corner",
            var_name="Driver",
            value_name="Value",
        )

        chart_data["Driver"] = chart_data["Driver"].map(
            {
                lec_col: "LEC",
                ver_col: "VER",
            }
        )

        fig = px.bar(
            chart_data,
            x="Corner",
            y="Value",
            color="Driver",
            barmode="group",
            title=metric.replace("_", " "),
            labels={
                "Corner": "Corner",
                "Value": "Value",
            },
        )

        fig.update_layout(height=500)

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("The selected metric is unavailable.")

    st.divider()

    st.subheader("Complete Corner Comparison")

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True,
    )


# ---------------------------------------------------------
# CORNER ANALYSIS
# ---------------------------------------------------------

elif page == "Corner Analysis":

    st.subheader("Corner Phase Analysis")

    phases = data["phases"]
    throttle = data["throttle"]

    if phases is None:
        st.error("Corner phase metrics file not found.")
        st.stop()

    available_corners = sorted(phases["Corner"].dropna().unique())

    selected_corner = st.selectbox(
        "Select corner",
        available_corners,
    )

    corner_data = phases[
        phases["Corner"] == selected_corner
    ]

    st.markdown(f"### Corner {selected_corner}")

    cols = st.columns(2)

    for index, driver in enumerate(["VER", "LEC"]):

        driver_row = corner_data[
            corner_data["Driver"] == driver
        ]

        if driver_row.empty:
            continue

        row = driver_row.iloc[0]

        with cols[index]:

            st.markdown(f"#### {driver}")

            st.metric(
                "Entry speed",
                f"{row['Entry_speed_kmh']:.1f} km/h",
            )

            st.metric(
                "Minimum-speed candidate",
                f"{row['Apex_candidate_speed_kmh']:.1f} km/h",
            )

            st.metric(
                "Speed 50m after candidate",
                f"{row['Speed_50m_after_apex_kmh']:.1f} km/h",
            )

            st.metric(
                "Speed 100m after candidate",
                f"{row['Speed_100m_after_apex_kmh']:.1f} km/h",
            )

            st.metric(
                "Acceleration onset detected",
                str(row["Acceleration_onset_detected"]),
            )

    st.divider()

    st.subheader("Corner Phase Dataset")

    st.dataframe(
        phases.sort_values(["Corner", "Driver"]),
        hide_index=True,
        use_container_width=True,
    )

    if throttle is not None:

        st.divider()

        st.subheader("Throttle Application Analysis")

        throttle_corner = throttle[
            throttle["Corner"] == selected_corner
        ]

        throttle_columns = [
            "Driver",
            "Corner",
            "Throttle_at_apex_pct",
            "Meaningful_throttle_status",
            "Meaningful_throttle_distance_after_apex_m",
            "Full_throttle_status",
            "Full_throttle_distance_after_apex_m",
        ]

        available_columns = [
            col for col in throttle_columns
            if col in throttle_corner.columns
        ]

        st.dataframe(
            throttle_corner[available_columns],
            hide_index=True,
            use_container_width=True,
        )

    st.info(
        "Engineering note: the minimum-speed candidate and throttle "
        "threshold crossings are analytical estimates from the current "
        "detection method. They are not verified physical apex or exact "
        "pedal-pickup points."
    )


# ---------------------------------------------------------
# CORNER-BY-CORNER ENGINEERING INSIGHTS
# ---------------------------------------------------------

elif page == "Corner Insights":

    st.subheader("Corner-by-Corner Performance Insights")

    comparison = data["comparison"]
    segments = data["segments"]

    if comparison is None or segments is None:
        st.error("Corner comparison or segment timing data is missing.")
        st.stop()

    merged = comparison.merge(
        segments,
        on="Corner",
        how="inner",
    )

    if merged.empty:
        st.error("No matching corner records found.")
        st.stop()

    merged = merged.sort_values("Corner")

    selected_corner = st.selectbox(
        "Select corner",
        merged["Corner"].tolist(),
        format_func=lambda x: f"Corner {int(x)}",
    )

    row = merged[
        merged["Corner"] == selected_corner
    ].iloc[0]

    st.markdown(f"### Corner {int(selected_corner)}")

    st.caption(
        "VER minus LEC. Positive speed differences favour VER "
        "in speed; negative time differences mean VER completed "
        "the measured segment faster."
    )

    # Metric definitions.
    metrics = [
        (
            "Entry speed",
            "Entry_speed_kmh_VER_minus_LEC",
            "km/h",
            1,
        ),
        (
            "Minimum-speed candidate",
            "Apex_candidate_speed_kmh_VER_minus_LEC",
            "km/h",
            1,
        ),
        (
            "Throttle at candidate",
            "Throttle_at_apex_pct_VER_minus_LEC",
            "%",
            1,
        ),
        (
            "Speed at 50m",
            "Speed_50m_after_apex_kmh_VER_minus_LEC",
            "km/h",
            1,
        ),
        (
            "Speed at 100m",
            "Speed_100m_after_apex_kmh_VER_minus_LEC",
            "km/h",
            1,
        ),
        (
            "Segment time to 100m",
            "Total_start_to_100m_time_s_VER_minus_LEC",
            "seconds",
            4,
        ),
    ]

    cols = st.columns(3)

    for index, (label, column, unit, decimals) in enumerate(metrics):

        value = row[column]

        if pd.isna(value):
            display = "N/A"
        else:
            display = f"{value:+.{decimals}f} {unit}"

        with cols[index % 3]:
            st.metric(
                label,
                display,
                help=(
                    "Positive speed or throttle difference means "
                    "VER has the higher value. Positive time difference "
                    "means VER took longer."
                ),
            )

    st.divider()

    # Direct driver comparison.
    st.subheader("Driver Performance Breakdown")

    breakdown = pd.DataFrame({
        "Metric": [
            "Entry speed (km/h)",
            "Minimum-speed candidate (km/h)",
            "Throttle at candidate (%)",
            "Speed 50m after candidate (km/h)",
            "Speed 100m after candidate (km/h)",
            "Total segment time (s)",
        ],
        "VER": [
            row["Entry_speed_kmh_VER"],
            row["Apex_candidate_speed_kmh_VER"],
            row["Throttle_at_apex_pct_VER"],
            row["Speed_50m_after_apex_kmh_VER"],
            row["Speed_100m_after_apex_kmh_VER"],
            row["Total_start_to_100m_time_s_VER"],
        ],
        "LEC": [
            row["Entry_speed_kmh_LEC"],
            row["Apex_candidate_speed_kmh_LEC"],
            row["Throttle_at_apex_pct_LEC"],
            row["Speed_50m_after_apex_kmh_LEC"],
            row["Speed_100m_after_apex_kmh_LEC"],
            row["Total_start_to_100m_time_s_LEC"],
        ],
    })

    st.dataframe(
        breakdown.round(3),
        hide_index=True,
        use_container_width=True,
    )

    st.divider()

    # Compare measured segment times across all detected corners.
    st.subheader("Segment Time Comparison Across Corners")

    time_column = "Total_start_to_100m_time_s_VER_minus_LEC"

    chart = px.bar(
        merged,
        x="Corner",
        y=time_column,
        color=time_column,
        color_continuous_midpoint=0,
        labels={
            "Corner": "Corner",
            time_column: "VER minus LEC (seconds)",
        },
        title="Measured Segment Time Difference",
    )

    chart.add_hline(
        y=0,
        line_dash="dash",
    )

    chart.update_layout(height=450)

    st.plotly_chart(
        chart,
        use_container_width=True,
    )

    # Descriptive classification only.
    st.subheader("Segment Time Summary")

    ver_faster = (
        merged[time_column] < 0
    ).sum()

    lec_faster = (
        merged[time_column] > 0
    ).sum()

    equal_or_missing = len(merged) - ver_faster - lec_faster

    c1, c2, c3 = st.columns(3)

    c1.metric("VER shorter segments", int(ver_faster))
    c2.metric("LEC shorter segments", int(lec_faster))
    c3.metric("Equal or unavailable", int(equal_or_missing))

    st.info(
        "These comparisons describe the measured braking-start-to-100m "
        "segments using the current analysis reference points. They do "
        "not isolate pure corner performance or establish overall driver "
        "superiority. Minimum-speed candidates are not verified apexes."
    )

    with st.expander("View complete engineering comparison"):

        st.dataframe(
            merged,
            hide_index=True,
            use_container_width=True,
        )

# ---------------------------------------------------------
# SEGMENT TIMING
# ---------------------------------------------------------

elif page == "Segment Timing":

    st.subheader("Corner Segment Time Comparison")

    segments = data["segments"]

    if segments is None:
        st.error("Segment timing dataset not found.")
        st.stop()

    st.markdown(
        "Negative VER minus LEC values mean VER recorded a shorter "
        "segment time. Positive values mean LEC recorded a shorter time."
    )

    timing_metric = st.selectbox(
        "Select timing metric",
        [
            "Total_start_to_100m_time_s",
            "Start_to_apex_time_s",
            "Apex_to_50m_time_s",
            "Apex_to_100m_time_s",
        ],
        format_func=lambda x: x.replace("_", " "),
    )

    ver_col = f"{timing_metric}_VER"
    lec_col = f"{timing_metric}_LEC"

    if ver_col in segments.columns and lec_col in segments.columns:

        timing_chart = segments[
            ["Corner", ver_col, lec_col]
        ].melt(
            id_vars="Corner",
            var_name="Driver",
            value_name="Time",
        )

        timing_chart["Driver"] = timing_chart["Driver"].map(
            {
                ver_col: "VER",
                lec_col: "LEC",
            }
        )

        fig = px.bar(
            timing_chart,
            x="Corner",
            y="Time",
            color="Driver",
            barmode="group",
            labels={
                "Time": "Elapsed time (seconds)",
                "Corner": "Corner",
            },
            title=timing_metric.replace("_", " "),
        )

        fig.update_layout(height=450)

        st.plotly_chart(fig, use_container_width=True)

    delta_col = f"{timing_metric}_VER_minus_LEC"

    if delta_col in segments.columns:

        st.subheader("VER minus LEC")

        delta_fig = px.bar(
            segments,
            x="Corner",
            y=delta_col,
            color=delta_col,
            color_continuous_midpoint=0,
            labels={
                delta_col: "Time difference (seconds)",
                "Corner": "Corner",
            },
        )

        delta_fig.add_hline(y=0, line_dash="dash")

        st.plotly_chart(
            delta_fig,
            use_container_width=True,
        )

    st.divider()

    st.subheader("Full Segment Timing Dataset")

    st.dataframe(
        segments,
        hide_index=True,
        use_container_width=True,
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "F1 Performance Engineering | Bahrain 2024 Qualifying | "
    "Analysis based on collected FastF1 telemetry and derived CSV datasets."
)

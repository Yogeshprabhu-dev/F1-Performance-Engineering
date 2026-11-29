"""F1 Performance Engineering — Complete Interactive Platform."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.data_loader import find_telemetry_paths, load_manifest, load_session_laps
from dashboard.pages_core import compute_lap_comparison, prepare_telemetry_comparison
from plotly.subplots import make_subplots
from src.engineering.telemetry_pipeline import prepare_position_track
from src.analysis.driver_comparison import compare_drivers
from src.analysis.race_conditions import classify_sector_timestamps
from src.analysis.tyre_analysis import evaluate_linear_degradation_cv, summarize_tyre_stints
from src.data_collection.live.live_status import resolve_data_mode
from src.data_collection.live.replay_client import LiveReplayController
from src.models.training.lap_time_model import train_and_evaluate_lap_model
from src.strategy.simulation.race_simulator import (
    StintPlan,
    StrategyConfig,
    build_stints_from_pit_laps,
    compare_strategies,
    extract_historical_race_context,
    simulate_lap_progression,
)
from src.validation.quality_report import summarize_manifest

st.set_page_config(page_title="F1 Performance Engineering", page_icon="🏎️", layout="wide")

st.sidebar.title("🏎️ F1 Performance Engineering")
status = resolve_data_mode(live_stream_active=False, cache_available=True)
st.sidebar.info(f"Mode: **{status.mode.value}**\n\n{status.note}")

PAGES = [
    "Overview",
    "Live Timing",
    "Live Replay",
    "Season Explorer",
    "Lap Comparison",
    "Driver Comparison",
    "Telemetry Analysis",
    "Track Map & Racing Line",
    "Corner Analysis",
    "Tyre Performance",
    "Race Strategy Simulator",
    "Race Conditions",
    "ML & Model Evaluation",
    "Data Quality",
]
section = st.sidebar.radio("Navigation", PAGES)

manifest = load_manifest()


def select_session_ui(key_prefix: str, default_session: str | None = None) -> tuple[int, str, str, str]:
    """Reusable Season / Grand Prix / Session selector."""
    seasons = sorted(manifest["season"].unique())
    season = st.sidebar.selectbox("Season", seasons, key=f"{key_prefix}_season")
    m_s = manifest[manifest["season"] == season]
    events = list(dict.fromkeys(m_s["event_name"].tolist()))
    event = st.sidebar.selectbox("Grand Prix", events, key=f"{key_prefix}_event")
    m_e = m_s[m_s["event_name"] == event]
    sessions = list(dict.fromkeys(m_e["session_name"].tolist()))
    default_idx = sessions.index(default_session) if (default_session and default_session in sessions) else 0
    sess = st.sidebar.selectbox("Session", sessions, index=default_idx, key=f"{key_prefix}_sess")
    row = m_e[m_e["session_name"] == sess].iloc[0]
    return int(season), str(event), str(sess), str(row["laps_file"])


if section == "Overview":
    st.title("F1 Performance Engineering Platform")
    summary = summarize_manifest()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Sessions", summary["total_sessions"])
    c2.metric("Total Lap Records", f"{summary['total_lap_records']:,}")
    c3.metric("Seasons", "2024 – 2025")
    c4.metric("Data Mode", status.mode.value)

    if not manifest.empty:
        by_season = manifest.groupby("season", as_index=False)["lap_records"].sum()
        fig = px.bar(by_season, x="season", y="lap_records", title="Collected Lap Records by Season", template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

elif section == "Live Timing":
    st.title("Live Timing Status")
    st.warning("No active live SignalR stream detected. Displaying latest validated historical status.")
    st.write(f"**Mode:** {status.mode.value} | **Source:** {status.source_name} | **Updated (UTC):** {status.last_updated_utc}")

elif section == "Live Replay":
    st.title("LIVE REPLAY — Recorded Session Playback")
    st.info("**Mode:** `LIVE REPLAY` (replaying recorded `.jsonl` messages; never labeled as `LIVE`).")

    live_dir = Path("data/raw/live")
    recordings = sorted(live_dir.rglob("*.jsonl")) if live_dir.exists() else []

    ctrl: LiveReplayController | None = st.session_state.get("replay_ctrl")

    if recordings:
        rec_choice = st.selectbox("Select Recording", [str(p) for p in recordings])
        if st.button("Load Selected Recording"):
            ctrl = LiveReplayController.from_file(rec_choice)
            st.session_state["replay_ctrl"] = ctrl
    else:
        st.warning("No `.jsonl` recordings found in `data/raw/live/`. Upload a genuine previously recorded `.jsonl` file below.")
        uploaded = st.file_uploader("Upload recorded `.jsonl` live timing file", type=["jsonl", "txt"])
        if uploaded is not None and st.button("Load Uploaded Recording"):
            lines = uploaded.getvalue().decode("utf-8", errors="replace").splitlines()
            ctrl = LiveReplayController(lines, source_name=uploaded.name)
            st.session_state["replay_ctrl"] = ctrl

    if ctrl is not None:
        c1, c2, c3, c4, c5 = st.columns(5)
        if c1.button("Start"):
            ctrl.start()
        if c2.button("Pause"):
            ctrl.pause()
        if c3.button("Resume"):
            ctrl.resume()
        if c4.button("Stop"):
            ctrl.stop()
        ctrl.speed = c5.selectbox("Speed", [0.5, 1.0, 2.0, 5.0], index=1)

        if ctrl.is_playing and not ctrl.is_paused:
            ctrl.step()

        s = ctrl.state
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Source", ctrl.source_name)
        m2.metric("Messages Processed", s.message_count)
        m3.metric("Parser Errors", s.validation_errors)
        m4.metric("Track / Session", f"{s.track_status} / {s.session_status}")
        st.progress(ctrl.progress, text=f"Replay Progress: {ctrl.index}/{len(ctrl.lines)} | Last TS: {s.last_update_utc or 'N/A'}")

        if s.drivers:
            tower = pd.DataFrame([
                {
                    "Pos": d.position,
                    "Driver": d.driver_number,
                    "LastLap": d.last_lap,
                    "BestLap": d.best_lap,
                    "Gap": d.gap_to_leader,
                    "Compound": d.compound,
                    "InPit": d.in_pit,
                    "Speed": d.speed,
                    "Gear": d.gear,
                }
                for d in s.drivers.values()
            ]).sort_values("Pos", na_position="last")
            st.subheader("Live Timing Tower")
            st.dataframe(tower, use_container_width=True)

        if s.race_control_messages:
            st.subheader("Race Control Messages")
            st.dataframe(pd.DataFrame(s.race_control_messages), use_container_width=True)

elif section == "Season Explorer":
    st.title("Season Explorer (2024 & 2025)")
    season = st.selectbox("Season", sorted(manifest["season"].unique()))
    st.dataframe(manifest[manifest["season"] == season], use_container_width=True)

elif section == "Lap Comparison":
    st.title("Lap & Sector Comparison")
    season, event, sess, laps_file = select_session_ui("lap")
    laps_df = load_session_laps(laps_file)
    drivers = sorted(laps_df["Driver"].dropna().unique().tolist())
    c1, c2 = st.columns(2)
    idx_ver = drivers.index("VER") if "VER" in drivers else 0
    idx_lec = drivers.index("LEC") if "LEC" in drivers else min(1, len(drivers) - 1)
    drv_a = c1.selectbox("Driver A", drivers, index=idx_ver)
    drv_b = c2.selectbox("Driver B", drivers, index=idx_lec)

    laps_a = sorted(laps_df[laps_df["Driver"] == drv_a]["LapNumber"].dropna().astype(int).unique().tolist())
    laps_b = sorted(laps_df[laps_df["Driver"] == drv_b]["LapNumber"].dropna().astype(int).unique().tolist())
    lap_a = c1.selectbox("Lap A", laps_a, index=0) if laps_a else None
    lap_b = c2.selectbox("Lap B", laps_b, index=0) if laps_b else None

    res = compute_lap_comparison(laps_df, drv_a, drv_b, lap_a, lap_b)
    if res.get("selected_delta_s") is not None:
        st.metric(f"Selected Lap Delta ({drv_a} - {drv_b})", f"{res['selected_delta_s']:+.3f} s")
    st.caption(f"Excluded invalid laps — {drv_a}: {res['excluded_a']}, {drv_b}: {res['excluded_b']}")
    st.dataframe(res["summary"], use_container_width=True)

    both = pd.concat([res["valid_a"], res["valid_b"]], ignore_index=True)
    if not both.empty:
        fig = px.line(both, x="LapNumber", y="LapTimeSeconds", color="Driver", title=f"{event} ({sess}) — Lap Times", template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

elif section == "Driver Comparison":
    st.title("Multi-Driver Performance Comparison")
    season, event, sess, laps_file = select_session_ui("drv")
    laps_df = load_session_laps(laps_file)
    drivers = sorted(laps_df["Driver"].dropna().unique().tolist())
    selected = st.multiselect("Select Drivers (leave empty for all)", drivers, default=drivers[:5])
    comp = compare_drivers(laps_df, drivers=selected if selected else None, valid_only=True)
    st.dataframe(comp, use_container_width=True)
    if not comp.empty:
        st.download_button("Export Driver Comparison (CSV)", comp.to_csv(index=False).encode("utf-8"), file_name=f"driver_comparison_{season}_{event}_{sess}.csv", mime="text/csv")
    if not comp.empty and "BestLapSeconds" in comp.columns:
        fig = px.bar(comp, x="Driver", y="BestLapSeconds", title=f"{event} ({sess}) — Best Lap Comparison", template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

elif section == "Telemetry Analysis":
    st.title("Telemetry Analysis")
    season, event, sess, laps_file = select_session_ui("tel")
    laps_df = load_session_laps(laps_file)
    drivers = sorted(laps_df["Driver"].dropna().unique().tolist())
    c1, c2 = st.columns(2)
    idx_ver = drivers.index("VER") if "VER" in drivers else 0
    idx_lec = drivers.index("LEC") if "LEC" in drivers else min(1, len(drivers) - 1)
    drv_a = c1.selectbox("Driver A", drivers, index=idx_ver)
    drv_b = c2.selectbox("Driver B", drivers, index=idx_lec)

    car_a_path, _ = find_telemetry_paths(laps_file, drv_a)
    car_b_path, _ = find_telemetry_paths(laps_file, drv_b)
    if not car_a_path:
        st.warning(f"No car telemetry CSV found for {drv_a} in {event} ({sess}).")
    else:
        car_a = pd.read_csv(car_a_path)
        car_b = pd.read_csv(car_b_path) if car_b_path else pd.DataFrame()
        aligned = prepare_telemetry_comparison(car_a, car_b)
        df_a = aligned["driver_a"].assign(Driver=drv_a)
        df_b = aligned["driver_b"].assign(Driver=drv_b) if not aligned["driver_b"].empty else pd.DataFrame()

        if df_a.empty:
            st.warning(f"Telemetry for {drv_a} could not be aligned (missing Speed/Time).")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"{drv_a} Max Speed", f"{df_a['Speed'].max():.1f} km/h" if "Speed" in df_a else "N/A")
            m2.metric(f"{drv_a} Avg Speed", f"{df_a['Speed'].mean():.1f} km/h" if "Speed" in df_a else "N/A")
            m3.metric(f"{drv_a} Max RPM", f"{df_a['RPM'].max():.0f}" if "RPM" in df_a else "N/A")
            m4.metric("Distance Coverage", f"{df_a['Distance'].max():.0f} m")

            if df_a["is_large_gap"].any():
                st.warning(f"Large telemetry gaps detected in {drv_a}: {int(df_a['is_large_gap'].sum())} grid points left uninterpolated.")

            plot_df = pd.concat([df_a, df_b], ignore_index=True)
            channels = [c for c in ("Speed", "Throttle", "Brake", "nGear", "RPM", "DRS") if c in plot_df.columns]

            # Combined synchronized multi-panel chart
            panel_chs = [c for c in ("Speed", "Throttle", "Brake", "nGear", "RPM") if c in plot_df.columns]
            if panel_chs:
                sub = make_subplots(rows=len(panel_chs), cols=1, shared_xaxes=True, subplot_titles=panel_chs, vertical_spacing=0.04)
                for r_idx, ch in enumerate(panel_chs, start=1):
                    for drv_name, d_grp in plot_df.groupby("Driver"):
                        sub.add_trace(go.Scatter(x=d_grp["Distance"], y=d_grp[ch], name=f"{drv_name} {ch}", showlegend=(r_idx == 1)), row=r_idx, col=1)
                sub.update_layout(height=220 * len(panel_chs), template="plotly_dark", title=f"Combined Telemetry — {event} ({sess})")
                sub.update_xaxes(title_text="Distance (m)", row=len(panel_chs), col=1)
                st.plotly_chart(sub, use_container_width=True)

            # Individual channel charts
            for ch in channels:
                fig = px.line(plot_df, x="Distance", y=ch, color="Driver", title=f"{ch} vs Distance (m)", template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)

elif section == "Track Map & Racing Line":
    st.title("Track Map & Racing Line")
    season, event, sess, laps_file = select_session_ui("map")
    laps_df = load_session_laps(laps_file)
    drivers = sorted(laps_df["Driver"].dropna().unique().tolist())

    c1, c2, c3 = st.columns(3)
    idx_ver = drivers.index("VER") if "VER" in drivers else 0
    drv_a = c1.selectbox("Driver A", drivers, index=idx_ver)
    comp_opts = ["None"] + drivers
    idx_lec = comp_opts.index("LEC") if "LEC" in comp_opts else 0
    drv_b = c2.selectbox("Comparison Driver (Optional)", comp_opts, index=idx_lec)
    mode = c3.selectbox("Display Mode", ["Speed-Colored Racing Line", "Racing Line", "Circuit Outline", "Two-Driver Comparison"])

    car_a_path, pos_a_path = find_telemetry_paths(laps_file, drv_a)
    if not pos_a_path:
        st.warning(f"No position telemetry (X/Y) found for {drv_a} in {event} ({sess}).")
    else:
        pos_a = pd.read_csv(pos_a_path)
        car_a = pd.read_csv(car_a_path) if car_a_path else None
        track_a = prepare_position_track(pos_a, car_a)

        if track_a.empty:
            st.warning("Position telemetry contains no valid X/Y coordinates.")
        else:
            fig = go.Figure()
            if mode == "Speed-Colored Racing Line" and "Speed" in track_a.columns and track_a["Speed"].notna().any():
                fig.add_trace(go.Scatter(
                    x=track_a["X"], y=track_a["Y"], mode="lines+markers",
                    line=dict(color="rgba(255,255,255,0.25)", width=4),
                    marker=dict(size=5, color=track_a["Speed"], colorscale="Turbo", showscale=True, colorbar=dict(title="Speed (km/h)")),
                    name=f"{drv_a} Speed",
                    text=[f"Speed: {s:.0f} km/h" if pd.notna(s) else "" for s in track_a["Speed"]],
                    hoverinfo="text+x+y",
                ))
            else:
                line_color = "#888888" if mode == "Circuit Outline" else "#00E5FF"
                fig.add_trace(go.Scatter(x=track_a["X"], y=track_a["Y"], mode="lines", line=dict(color=line_color, width=3), name=drv_a))

            if mode == "Two-Driver Comparison" and drv_b != "None":
                car_b_path, pos_b_path = find_telemetry_paths(laps_file, drv_b)
                if pos_b_path:
                    track_b = prepare_position_track(pd.read_csv(pos_b_path), pd.read_csv(car_b_path) if car_b_path else None)
                    if not track_b.empty:
                        fig.add_trace(go.Scatter(x=track_b["X"], y=track_b["Y"], mode="lines", line=dict(color="#FF4B4B", width=2.5), name=drv_b))

            # Start/Finish marker
            fig.add_trace(go.Scatter(x=[track_a["X"].iloc[0]], y=[track_a["Y"].iloc[0]], mode="markers", marker=dict(size=10, color="#FFFFFF", symbol="star"), name="Start/Finish"))
            fig.update_layout(title=f"{event} ({sess}) — {mode}", template="plotly_dark", height=650)
            fig.update_yaxes(scaleanchor="x", scaleratio=1, showgrid=False, zeroline=False)
            fig.update_xaxes(showgrid=False, zeroline=False)
            st.plotly_chart(fig, use_container_width=True)

elif section == "Corner Analysis":
    st.title("Corner, Braking & Acceleration Analysis")
    corner_dir = Path("data/processed/2024/01_Bahrain_Grand_Prix/Qualifying/corner_analysis")
    detect_dir = Path("data/processed/2024/01_Bahrain_Grand_Prix/Qualifying/corner_detection")
    files = sorted(corner_dir.glob("*.csv")) if corner_dir.exists() else []
    files += sorted(detect_dir.glob("*.csv")) if detect_dir.exists() else []
    if files:
        chosen = st.selectbox("Corner / Braking / Acceleration Dataset (Bahrain 2024 Q)", [f.name for f in files])
        chosen_path = next(f for f in files if f.name == chosen)
        st.dataframe(pd.read_csv(chosen_path), use_container_width=True)
    else:
        st.warning("Corner analysis datasets are currently available for 2024 Bahrain Qualifying.")

elif section == "Tyre Performance":
    st.title("Tyre Performance & Degradation")
    season, event, sess, laps_file = select_session_ui("tyre")
    laps_df = load_session_laps(laps_file)
    stints = summarize_tyre_stints(laps_df)
    st.dataframe(stints, use_container_width=True)
    st.caption("Note: Degradation slopes are observational and confounded by fuel load, track evolution, and traffic.")

elif section == "Race Strategy Simulator":
    st.title("Data-Driven Race Strategy Simulator")
    season, event, sess, laps_file = select_session_ui("strat", default_session="Race")
    laps_df = load_session_laps(laps_file)
    drivers = sorted(laps_df["Driver"].dropna().unique().tolist()) if not laps_df.empty else ["VER"]
    idx_ver = drivers.index("VER") if "VER" in drivers else 0
    drv = st.selectbox("Reference Driver", drivers, index=idx_ver)

    ctx = extract_historical_race_context(laps_df, driver=drv)
    total_laps = ctx["total_laps"]
    obs_base = ctx["observed_base_lap_s"] or 92.0

    # 1. Historical Observations vs Simulation Assumptions
    obs_col, assump_col = st.columns(2)
    with obs_col:
        st.subheader("Historical Observations (Actual Data)")
        st.metric("Race Distance (Laps)", total_laps)
        st.metric("Observed 25th-Pct Clean Lap (s)", f"{obs_base:.3f}")
        st.write(f"**Observed Pit Laps ({drv}):** {ctx['historical_pit_laps'] or 'None recorded'}")
        if not ctx["historical_stints"].empty:
            st.dataframe(ctx["historical_stints"], use_container_width=True)

    with assump_col:
        st.subheader("Simulation Assumptions (User-Configured)")
        model_ver = st.selectbox("Strategy Model Version", ["Pace-Only (V2 Recommended)", "Evidence-Based Calibrated (V2 Experimental)", "Historical Baseline (V1)"])
        num_stops = st.radio("Pit Stops", [1, 2, 3], index=1, horizontal=True)
        pit_loss = st.number_input("Pit Loss Assumption (s)", min_value=10.0, max_value=35.0, value=22.0)
        base_lap = st.number_input("Base Lap Time (s)", min_value=60.0, max_value=140.0, value=float(obs_base))
        scenario = st.selectbox("Track Scenario", ["Green Flag", "Safety Car at Pit 1", "VSC at Pit 1"])

    compounds_avail = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
    st.subheader("Custom Stint & Pit-Lap Configuration")
    stint_cols = st.columns(num_stops + 1)
    custom_compounds = [
        stint_cols[i].selectbox(f"Stint {i + 1} Compound", compounds_avail, index=min(i, 2), key=f"stint_c_{i}")
        for i in range(num_stops + 1)
    ]
    pit_cols = st.columns(num_stops)
    custom_pits = []
    prev_pit = 1
    for i in range(num_stops):
        default_p = min(total_laps - (num_stops - i), max(prev_pit + 1, int(total_laps * (i + 1) / (num_stops + 1))))
        p_lap = pit_cols[i].slider(f"Pit Stop {i + 1} Lap", min_value=prev_pit + 1, max_value=total_laps - (num_stops - i), value=default_p, key=f"pit_l_{i}")
        custom_pits.append(int(p_lap))
        prev_pit = int(p_lap)

    custom_stints = build_stints_from_pit_laps(total_laps, custom_compounds, custom_pits)
    deg_map = {"SOFT": 0.08, "MEDIUM": 0.05, "HARD": 0.03, "INTERMEDIATE": 0.04, "WET": 0.05}
    deg_map.update(ctx["observed_deg_slopes"])
    cfg = StrategyConfig(
        total_laps=total_laps,
        base_lap_time_s=float(base_lap),
        pit_loss_s=float(pit_loss),
        deg_per_lap_s=deg_map,
        parameter_source="observed_pace_plus_configured_assumptions",
    )

    sc_laps = [custom_pits[0]] if scenario == "Safety Car at Pit 1" else None
    vsc_laps = [custom_pits[0]] if scenario == "VSC at Pit 1" else None

    half = total_laps // 2
    third = total_laps // 3
    qtr = total_laps // 4
    plans = {
        f"Custom ({num_stops}-Stop)": custom_stints,
        "Ref 1-Stop (M -> H)": [StintPlan("MEDIUM", half), StintPlan("HARD", total_laps - half)],
        "Ref 2-Stop (S -> M -> H)": [StintPlan("SOFT", third), StintPlan("MEDIUM", third), StintPlan("HARD", total_laps - 2 * third)],
        "Ref 3-Stop (S -> S -> M -> H)": [StintPlan("SOFT", qtr), StintPlan("SOFT", qtr), StintPlan("MEDIUM", qtr), StintPlan("HARD", total_laps - 3 * qtr)],
    }
    comp = compare_strategies(plans, cfg, sc_pit_laps=sc_laps, vsc_pit_laps=vsc_laps)
    st.subheader("Strategy Comparison & Ranking")
    st.dataframe(comp, use_container_width=True)

    prog = simulate_lap_progression(custom_stints, cfg, sc_pit_laps=sc_laps, vsc_pit_laps=vsc_laps)
    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        fig_bar = px.bar(comp, x="strategy", y="total_time_s", color="delta_to_best_s", title="Predicted Total Race Time (s)", template="plotly_dark")
        st.plotly_chart(fig_bar, use_container_width=True)
    with c_chart2:
        fig_prog = px.line(prog, x="LapNumber", y="PredictedLapTime_s", color="Compound", title=f"Predicted Lap-Time Progression — Custom ({num_stops}-Stop)", template="plotly_dark")
        for p_lap in custom_pits:
            fig_prog.add_vline(x=p_lap, line_dash="dash", line_color="#FF4B4B")
        st.plotly_chart(fig_prog, use_container_width=True)

    # Tyre Stint Timeline
    timeline_rows = []
    cur = 1
    for idx_s, s_plan in enumerate(custom_stints, start=1):
        timeline_rows.append({"Strategy": f"Custom ({num_stops}-Stop)", "Stint": f"Stint {idx_s}: {s_plan.compound}", "Compound": s_plan.compound, "StartLap": cur, "Laps": s_plan.laps})
        cur += s_plan.laps
    fig_tl = px.bar(pd.DataFrame(timeline_rows), x="Laps", y="Strategy", color="Compound", orientation="h", title="Tyre Stint Timeline", template="plotly_dark")
    st.plotly_chart(fig_tl, use_container_width=True)

    # Calibration, Uncertainty & Backtest Section
    st.subheader("Calibration, Uncertainty & Out-of-Sample Validation")
    from src.strategy.calibration.uncertainty import run_strategy_uncertainty
    import json as _json

    unc_df = run_strategy_uncertainty(plans, cfg, n_sim=200)
    st.markdown("**Monte Carlo Strategy Uncertainty (200 runs, 90% interval — model-based, not guarantees):**")
    st.dataframe(unc_df, use_container_width=True)

    cal_path = Path("reports/strategy_validation/calibration_summary.json")
    pit_events_path = Path("reports/strategy_validation/calibrated_pit_events.csv")
    if cal_path.exists():
        cal_data = _json.loads(cal_path.read_text(encoding="utf-8"))
        green_stats = cal_data.get("pit_loss_calibration", {}).get("by_condition", {}).get("GREEN", {})
        oos = cal_data.get("out_of_sample_validation", {})
        c_cal1, c_cal2, c_cal3, c_cal4 = st.columns(4)
        c_cal1.metric("Historical Races", cal_data.get("total_races_inspected", 0))
        c_cal2.metric("Green Pit-Stop Samples", green_stats.get("count", 0))
        c_cal3.metric("Calibrated Green Pit Loss", f"{cal_data.get('pit_loss_calibration', {}).get('calibrated_green_pit_loss_s', 22.0)} s")
        c_cal4.metric("OOS MAE (12 Races)", f"{oos.get('calibrated_metrics', {}).get('mae', 0.0)} s")

        if pit_events_path.exists():
            pe_df = pd.read_csv(pit_events_path)
            fig_pit = px.histogram(pe_df[pe_df["Condition"] == "GREEN"], x="TotalPitLoss_s", nbins=40, title="Empirical Green-Flag Total Pit Loss Distribution (2024-2025)", template="plotly_dark")
            fig_pit.add_vline(x=22.0, line_dash="dash", line_color="#FF4B4B", annotation_text="22.0s Baseline")
            st.plotly_chart(fig_pit, use_container_width=True)
    else:
        st.info("Run scripts/run_strategy_calibration.py to generate empirical calibration reports.")

    # Selected Circuit Map
    car_p, pos_p = find_telemetry_paths(laps_file, drv)
    if pos_p:
        track = prepare_position_track(pd.read_csv(pos_p), pd.read_csv(car_p) if car_p else None)
        if not track.empty:
            fig_map = go.Figure()
            fig_map.add_trace(go.Scatter(x=track["X"], y=track["Y"], mode="lines", line=dict(color="#00E5FF", width=3), name=f"{drv} Track Outline"))
            fig_map.add_trace(go.Scatter(x=[track["X"].iloc[0]], y=[track["Y"].iloc[0]], mode="markers", marker=dict(size=10, color="#FFFFFF", symbol="star"), name="Start/Finish"))
            fig_map.update_layout(title=f"{event} ({sess}) — Circuit Map", template="plotly_dark", height=450)
            fig_map.update_yaxes(scaleanchor="x", scaleratio=1, showgrid=False, zeroline=False)
            fig_map.update_xaxes(showgrid=False, zeroline=False)
            st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.info(f"Position telemetry unavailable for {drv} in {event} ({sess}).")

elif section == "Race Conditions":
    st.title("Race Conditions & Interruption Analysis (São Paulo 2024)")
    audit_path = Path("reports/quality/2024_R21_complete_lap_context_audit.csv")
    if audit_path.exists():
        df = pd.read_csv(audit_path)
        st.metric("Total Audited Records", len(df))
        st.dataframe(df.head(100), use_container_width=True)
    else:
        st.info("São Paulo 2024 audit CSV not found at reports/quality/2024_R21_complete_lap_context_audit.csv.")

elif section == "ML & Model Evaluation":
    st.title("Machine Learning & Unseen-Event Evaluation")
    season, event, sess, laps_file = select_session_ui("ml")
    laps_df = load_session_laps(laps_file)
    if {"TyreLife", "LapNumber", "LapTimeSeconds", "Driver"}.issubset(laps_df.columns):
        try:
            res = train_and_evaluate_lap_model(laps_df, feature_cols=["TyreLife", "LapNumber"], group_col="Driver")
            c1, c2, c3 = st.columns(3)
            c1.metric("Test MAE (s)", f"{res['test_metrics']['mae']:.3f}")
            c2.metric("Test RMSE (s)", f"{res['test_metrics']['rmse']:.3f}")
            c3.metric("Baseline MAE (s)", f"{res['baseline_metrics']['mae']:.3f}")
        except Exception as exc:
            st.warning(f"Model evaluation skipped: {exc}")
    else:
        st.warning("Required ML columns (TyreLife, LapNumber, LapTimeSeconds, Driver) unavailable for this session.")

elif section == "Data Quality":
    st.title("Data Quality & Manifest Summary")
    st.json(summarize_manifest())

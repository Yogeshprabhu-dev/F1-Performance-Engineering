"""Integration tests for Race Strategy Simulator across 3 circuits."""

import pandas as pd
from dashboard.data_loader import load_manifest, load_session_laps, find_telemetry_paths
from src.strategy.simulation.race_simulator import (
    StrategyConfig,
    build_stints_from_pit_laps,
    compare_strategies,
    extract_historical_race_context,
    simulate_lap_progression,
)


def test_strategy_simulator_across_three_circuits():
    manifest = load_manifest()
    circuits = ["Bahrain Grand Prix", "Saudi Arabian Grand Prix", "Australian Grand Prix"]
    for event in circuits:
        row = manifest[(manifest["season"] == 2024) & (manifest["event_name"] == event) & (manifest["session_name"] == "Race")].iloc[0]
        laps_df = load_session_laps(row["laps_file"])
        ctx = extract_historical_race_context(laps_df, driver="VER")
        assert ctx["total_laps"] >= 50
        assert ctx["observed_base_lap_s"] is not None

        total_laps = ctx["total_laps"]
        one_stop = build_stints_from_pit_laps(total_laps, ["MEDIUM", "HARD"], [total_laps // 2])
        two_stop = build_stints_from_pit_laps(total_laps, ["SOFT", "MEDIUM", "HARD"], [total_laps // 3, 2 * (total_laps // 3)])
        three_stop = build_stints_from_pit_laps(total_laps, ["SOFT", "SOFT", "MEDIUM", "HARD"], [12, 26, 40])

        cfg = StrategyConfig(total_laps=total_laps, base_lap_time_s=ctx["observed_base_lap_s"], pit_loss_s=22.0)
        comp = compare_strategies({"1-Stop": one_stop, "2-Stop": two_stop, "3-Stop": three_stop}, cfg, sc_pit_laps=[total_laps // 2])
        assert len(comp) == 3
        prog = simulate_lap_progression(two_stop, cfg, vsc_pit_laps=[total_laps // 3])
        assert len(prog) == total_laps
        assert prog["IsPitLap"].sum() == 2

        _, pos_path = find_telemetry_paths(row["laps_file"], "VER")
        assert pos_path is not None

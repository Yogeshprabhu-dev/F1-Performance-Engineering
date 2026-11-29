"""Monte Carlo strategy uncertainty and ranking stability analysis."""

from __future__ import annotations

from typing import Dict, List
import numpy as np
import pandas as pd

from src.strategy.simulation.race_simulator import StintPlan, StrategyConfig, simulate_strategy


def run_strategy_uncertainty(
    plans: Dict[str, List[StintPlan]],
    cfg: StrategyConfig,
    pit_loss_std_s: float = 1.5,
    pace_std_s: float = 0.25,
    n_sim: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Estimate lower/upper 90% race-time bounds and win-rate via Monte Carlo."""
    rng = np.random.default_rng(seed)
    results: Dict[str, List[float]] = {name: [] for name in plans}

    for _ in range(n_sim):
        sim_cfg = StrategyConfig(
            total_laps=cfg.total_laps,
            base_lap_time_s=float(cfg.base_lap_time_s + rng.normal(0.0, pace_std_s)),
            pit_loss_s=float(max(5.0, cfg.pit_loss_s + rng.normal(0.0, pit_loss_std_s))),
            compound_offsets_s=cfg.compound_offsets_s,
            deg_per_lap_s=cfg.deg_per_lap_s,
        )
        for name, stints in plans.items():
            results[name].append(float(simulate_strategy(stints, sim_cfg)["total_time_s"]))

    mat = pd.DataFrame(results)
    winners = mat.idxmin(axis=1).value_counts(normalize=True) * 100.0

    rows = []
    for name in plans:
        arr = mat[name].to_numpy()
        rows.append({
            "strategy": name,
            "median_time_s": round(float(np.median(arr)), 3),
            "p05_low_s": round(float(np.percentile(arr, 5)), 3),
            "p95_high_s": round(float(np.percentile(arr, 95)), 3),
            "win_frequency_pct": round(float(winners.get(name, 0.0)), 1),
        })
    return pd.DataFrame(rows).sort_values("median_time_s").reset_index(drop=True)

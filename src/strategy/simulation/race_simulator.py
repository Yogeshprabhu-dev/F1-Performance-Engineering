"""Configurable race strategy simulator distinguishing observed data from assumptions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.utils.time_utils import timedelta_to_seconds


@dataclass
class StintPlan:
    """Single stint in a race strategy."""

    compound: str
    laps: int


@dataclass
class StrategyConfig:
    """Configurable parameters for race strategy simulation."""

    total_laps: int
    base_lap_time_s: float
    pit_loss_s: float
    compound_offsets_s: Dict[str, float] = field(default_factory=lambda: {"SOFT": 0.0, "MEDIUM": 0.4, "HARD": 0.8, "INTERMEDIATE": 4.0, "WET": 8.0})
    deg_per_lap_s: Dict[str, float] = field(default_factory=lambda: {"SOFT": 0.08, "MEDIUM": 0.05, "HARD": 0.03, "INTERMEDIATE": 0.04, "WET": 0.05})
    sc_pit_loss_factor: float = 0.55
    vsc_pit_loss_factor: float = 0.70
    parameter_source: str = "configured_assumptions"


def build_stints_from_pit_laps(
    total_laps: int,
    compounds: List[str],
    pit_laps: List[int],
) -> List[StintPlan]:
    """Convert ordered pit-stop lap numbers and compounds into StintPlan objects."""
    if len(compounds) != len(pit_laps) + 1:
        raise ValueError("Number of compounds must equal number of pit stops + 1.")
    sorted_pits = sorted(pit_laps)
    boundaries = [0] + sorted_pits + [total_laps]
    stints: List[StintPlan] = []
    for i, comp in enumerate(compounds):
        length = boundaries[i + 1] - boundaries[i]
        if length <= 0:
            raise ValueError(f"Invalid pit-lap sequence {sorted_pits} for {total_laps} laps.")
        stints.append(StintPlan(compound=comp, laps=length))
    return stints


def extract_historical_race_context(
    laps_df: pd.DataFrame,
    driver: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract observed race distance, base pace, pit stops, and stints from lap_timing."""
    if laps_df is None or laps_df.empty:
        return {"total_laps": 57, "observed_base_lap_s": None, "historical_stints": pd.DataFrame(), "historical_pit_laps": [], "observed_deg_slopes": {}}

    df = laps_df.copy()
    if "LapTimeSeconds" not in df.columns and "LapTime" in df.columns:
        df["LapTimeSeconds"] = df["LapTime"].apply(timedelta_to_seconds)

    total_laps = int(df["LapNumber"].max()) if "LapNumber" in df.columns and df["LapNumber"].notna().any() else 57
    drv_df = df[df["Driver"] == driver].copy() if (driver and "Driver" in df.columns) else df.copy()

    valid = drv_df[drv_df["LapTimeSeconds"].notna() & (drv_df["LapTimeSeconds"] > 0)].copy()
    if "PitInTime" in valid.columns:
        valid = valid[valid["PitInTime"].isna()]
    if "PitOutTime" in valid.columns:
        valid = valid[valid["PitOutTime"].isna()]

    observed_base = float(valid["LapTimeSeconds"].quantile(0.25)) if not valid.empty else None

    pit_laps: List[int] = []
    if driver and "PitInTime" in drv_df.columns and "LapNumber" in drv_df.columns:
        pit_laps = sorted(drv_df.loc[drv_df["PitInTime"].notna(), "LapNumber"].dropna().astype(int).tolist())

    stints_rows = []
    if driver and {"Stint", "Compound", "LapNumber"}.issubset(drv_df.columns):
        for stint_id, grp in drv_df.groupby("Stint"):
            comps = grp["Compound"].dropna().unique().tolist()
            stints_rows.append({
                "Stint": int(stint_id),
                "Compound": comps[0] if comps else "UNKNOWN",
                "StartLap": int(grp["LapNumber"].min()),
                "EndLap": int(grp["LapNumber"].max()),
                "Laps": int(len(grp)),
            })

    deg_slopes: Dict[str, float] = {}
    if {"Compound", "TyreLife", "LapTimeSeconds"}.issubset(valid.columns):
        for comp, grp in valid.groupby("Compound"):
            clean_g = grp.dropna(subset=["TyreLife", "LapTimeSeconds"])
            if len(clean_g) >= 4 and clean_g["TyreLife"].std() > 0:
                deg_slopes[str(comp).upper()] = round(float(np.polyfit(clean_g["TyreLife"].astype(float), clean_g["LapTimeSeconds"].astype(float), 1)[0]), 4)

    return {
        "total_laps": total_laps,
        "observed_base_lap_s": round(observed_base, 3) if observed_base is not None else None,
        "historical_pit_laps": pit_laps,
        "historical_stints": pd.DataFrame(stints_rows),
        "observed_deg_slopes": deg_slopes,
    }


def simulate_lap_progression(
    stints: List[StintPlan],
    cfg: StrategyConfig,
    sc_pit_laps: Optional[List[int]] = None,
    vsc_pit_laps: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Simulate per-lap predicted pace, pit losses, and cumulative race time."""
    if sum(s.laps for s in stints) != cfg.total_laps:
        raise ValueError(f"Stint laps ({sum(s.laps for s in stints)}) must equal total_laps ({cfg.total_laps}).")

    sc_laps = set(sc_pit_laps or [])
    vsc_laps = set(vsc_pit_laps or [])
    rows = []
    cum_time = 0.0
    lap_num = 1

    for stint_idx, stint in enumerate(stints, start=1):
        comp = stint.compound.upper()
        offset = cfg.compound_offsets_s.get(comp, 0.5)
        deg = cfg.deg_per_lap_s.get(comp, 0.05)
        for age in range(1, stint.laps + 1):
            lap_time = cfg.base_lap_time_s + offset + deg * (age - 1)
            is_pit = (age == stint.laps) and (stint_idx < len(stints))
            pit_loss = 0.0
            if is_pit:
                if lap_num in sc_laps:
                    pit_loss = cfg.pit_loss_s * cfg.sc_pit_loss_factor
                elif lap_num in vsc_laps:
                    pit_loss = cfg.pit_loss_s * cfg.vsc_pit_loss_factor
                else:
                    pit_loss = cfg.pit_loss_s
            cum_time += lap_time + pit_loss
            rows.append({
                "LapNumber": lap_num,
                "Stint": stint_idx,
                "Compound": comp,
                "TyreAge": age,
                "PredictedLapTime_s": round(lap_time, 3),
                "PitLoss_s": round(pit_loss, 3),
                "CumulativeTime_s": round(cum_time, 3),
                "IsPitLap": is_pit,
            })
            lap_num += 1
    return pd.DataFrame(rows)


def simulate_strategy(
    stints: List[StintPlan],
    cfg: StrategyConfig,
    sc_pit_laps: Optional[List[int]] = None,
    vsc_pit_laps: Optional[List[int]] = None,
) -> Dict[str, object]:
    """Simulate total race time for a given stint plan."""
    prog = simulate_lap_progression(stints, cfg, sc_pit_laps=sc_pit_laps, vsc_pit_laps=vsc_pit_laps)
    total_time = float(prog["CumulativeTime_s"].iloc[-1]) if not prog.empty else 0.0
    return {
        "total_time_s": round(total_time, 3),
        "pit_stops": max(0, len(stints) - 1),
        "stints": " -> ".join(f"{s.compound}({s.laps})" for s in stints),
        "parameter_source": cfg.parameter_source,
    }


def compare_strategies(
    plans: Dict[str, List[StintPlan]],
    cfg: StrategyConfig,
    sc_pit_laps: Optional[List[int]] = None,
    vsc_pit_laps: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Compare multiple race strategies and rank by total race time."""
    rows = []
    for name, stints in plans.items():
        res = simulate_strategy(stints, cfg, sc_pit_laps=sc_pit_laps, vsc_pit_laps=vsc_pit_laps)
        res["strategy"] = name
        rows.append(res)
    df = pd.DataFrame(rows).sort_values("total_time_s").reset_index(drop=True)
    df["delta_to_best_s"] = (df["total_time_s"] - df["total_time_s"].min()).round(3)
    return df

"""Out-of-sample strategy model error investigation & rolling chronological validation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.strategy.calibration.pit_loss import BASELINE_PIT_LOSS_S, extract_pit_events, summarize_pit_loss
from src.strategy.calibration.reconstruction import reconstruct_race_chronological
from src.strategy.calibration.uncertainty import run_strategy_uncertainty
from src.strategy.simulation.race_simulator import StintPlan, StrategyConfig
from src.utils.time_utils import timedelta_to_seconds


def main() -> None:
    out_dir = Path("reports/strategy_validation")
    out_dir.mkdir(parents=True, exist_ok=True)

    m = pd.read_csv("data/manifests/season_collection_manifest.csv")
    races = m[m["session_name"] == "Race"].sort_values(["season", "round"]).reset_index(drop=True)
    test_races = races.head(12).copy()

    # 1. Train/Test Overlap Audit
    overlap_rows = []
    race_laps = {}
    all_pits = []
    for idx, r in test_races.iterrows():
        ev = f"{int(r['season'])}_{r['event_name']}"
        df = pd.read_csv(r["laps_file"])
        df["LapTimeSeconds"] = df["LapTime"].apply(timedelta_to_seconds)
        race_laps[ev] = (r, df)
        pits = extract_pit_events(df, event_name=ev)
        if not pits.empty:
            all_pits.append(pits)
        overlap_rows.append({
            "event": ev,
            "in_48_race_global_calibration": True,
            "in_loo_pit_train_for_self": False,
            "preceding_races_available_for_chronological": int(idx),
        })
    pd.DataFrame(overlap_rows).to_csv(out_dir / "train_test_overlap_audit.csv", index=False)
    pit_df = pd.concat(all_pits, ignore_index=True) if all_pits else pd.DataFrame()

    # 2. Rolling Chronological Validation (Lap 15) + Baselines + Uncertainty Coverage
    err_rows = []
    cov_rows = []
    pred_lap = 15

    for idx, r in test_races.iterrows():
        ev = f"{int(r['season'])}_{r['event_name']}"
        _, df = race_laps[ev]
        preceding_events = [f"{int(test_races.iloc[j]['season'])}_{test_races.iloc[j]['event_name']}" for j in range(idx)]
        train_pits = pit_df[pit_df["EventName"].isin(preceding_events)] if (not pit_df.empty and preceding_events) else pd.DataFrame()
        cal_pit = summarize_pit_loss(train_pits).get("calibrated_green_pit_loss_s", BASELINE_PIT_LOSS_S)

        max_lap = int(df["LapNumber"].max())
        finishers = df.groupby("Driver")["LapNumber"].max()
        finisher_drivers = finishers[finishers == max_lap].index.tolist()[:5]

        for drv in finisher_drivers:
            drv_df = df[df["Driver"] == drv]
            res_cal = reconstruct_race_chronological(df, drv, pred_lap, pit_loss_s=cal_pit)
            res_base = reconstruct_race_chronological(df, drv, pred_lap, pit_loss_s=BASELINE_PIT_LOSS_S)
            if "error_s" not in res_cal:
                continue

            # Simple pace-only baseline (no deg, no compound offset)
            obs_pace = res_cal["observed_pace_s"]
            elapsed = float(drv_df[drv_df["LapNumber"] <= pred_lap]["LapTimeSeconds"].dropna().sum())
            rem = max(0, max_lap - pred_lap)
            simple_pred = elapsed + rem * obs_pace
            actual = res_cal["actual_total_time_s"]

            pit_cnt = int(drv_df["PitInTime"].notna().sum()) if "PitInTime" in drv_df.columns else 0
            sc_exp = int(drv_df["TrackStatus"].astype(str).str.contains("4").sum()) if "TrackStatus" in drv_df.columns else 0
            vsc_exp = int(drv_df["TrackStatus"].astype(str).str.contains("6|7").sum()) if "TrackStatus" in drv_df.columns else 0

            # Uncertainty coverage check
            cfg_u = StrategyConfig(total_laps=max(1, rem), base_lap_time_s=obs_pace, pit_loss_s=cal_pit)
            unc = run_strategy_uncertainty({"Chronological": [StintPlan("MEDIUM", max(1, rem))]}, cfg_u, n_sim=100)
            p05 = float(unc.iloc[0]["p05_low_s"]) + elapsed
            p95 = float(unc.iloc[0]["p95_high_s"]) + elapsed
            covered = (p05 <= actual <= p95)

            err_rows.append({
                "Season": int(r["season"]),
                "GrandPrix": r["event_name"],
                "Driver": drv,
                "PredictionLap": pred_lap,
                "Predicted_Calibrated_s": res_cal["predicted_total_time_s"],
                "Predicted_Baseline_s": res_base["predicted_total_time_s"],
                "Predicted_SimplePace_s": round(simple_pred, 3),
                "Actual_s": actual,
                "SignedError_Cal_s": res_cal["error_s"],
                "AbsError_Cal_s": abs(res_cal["error_s"]),
                "SignedError_Simple_s": round(simple_pred - actual, 3),
                "AbsError_Simple_s": round(abs(simple_pred - actual), 3),
                "PitStops": pit_cnt,
                "SC_Laps": sc_exp,
                "VSC_Laps": vsc_exp,
                "CompletedLaps": max_lap,
            })
            cov_rows.append({
                "GrandPrix": r["event_name"],
                "Driver": drv,
                "Actual_s": actual,
                "P05_s": round(p05, 3),
                "P95_s": round(p95, 3),
                "Width_s": round(p95 - p05, 3),
                "Covered": covered,
            })

    err_df = pd.DataFrame(err_rows)
    cov_df = pd.DataFrame(cov_rows)
    err_df.to_csv(out_dir / "race_level_prediction_errors.csv", index=False)
    cov_df.to_csv(out_dir / "uncertainty_coverage.csv", index=False)

    err_df.groupby(["Season", "GrandPrix"], as_index=False)[["SignedError_Cal_s", "AbsError_Cal_s", "AbsError_Simple_s"]].mean().to_csv(out_dir / "error_by_race.csv", index=False)
    err_df.groupby("Driver", as_index=False)[["SignedError_Cal_s", "AbsError_Cal_s", "AbsError_Simple_s"]].mean().to_csv(out_dir / "error_by_driver.csv", index=False)

    def _m(col_signed: str) -> dict:
        a = err_df[col_signed].to_numpy()
        return {"MAE_s": round(float(np.mean(np.abs(a))), 3), "RMSE_s": round(float(np.sqrt(np.mean(a ** 2))), 3), "Bias_s": round(float(np.mean(a)), 3), "MedianAE_s": round(float(np.median(np.abs(a))), 3)}

    base_comp = pd.DataFrame([
        {"Model": "Calibrated_Chronological", **_m("SignedError_Cal_s")},
        {"Model": "Simple_Pace_Only", **_m("SignedError_Simple_s")},
    ])
    base_comp.to_csv(out_dir / "baseline_comparison.csv", index=False)
    print("Baseline comparison:\n", base_comp.to_string(index=False))
    print("90% Interval actual coverage (%):", round(float(cov_df["Covered"].mean() * 100.0), 1), "| Avg width (s):", round(float(cov_df["Width_s"].mean()), 1))


if __name__ == "__main__":
    main()

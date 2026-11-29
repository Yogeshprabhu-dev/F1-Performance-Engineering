"""Run chronological comparison of Strategy Model V2 candidates."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.strategy.calibration.model_v2 import compute_empirical_interval, predict_v2_candidate
from src.strategy.calibration.pit_loss import BASELINE_PIT_LOSS_S, extract_pit_events, summarize_pit_loss
from src.utils.time_utils import timedelta_to_seconds


def main() -> None:
    out_dir = Path("reports/strategy_validation")
    out_dir.mkdir(parents=True, exist_ok=True)

    m = pd.read_csv("data/manifests/season_collection_manifest.csv")
    races = m[m["session_name"] == "Race"].sort_values(["season", "round"]).reset_index(drop=True).head(12)

    candidates = ["pace_only", "pace_plus_pit", "pace_plus_tyre", "pace_plus_pit_and_tyre"]
    past_pits = []
    past_residuals = {c: [] for c in candidates}
    err_rows = []
    cov_rows = []

    for idx, r in races.iterrows():
        ev = f"{int(r['season'])}_{r['event_name']}"
        df = pd.read_csv(r["laps_file"])
        df["LapTimeSeconds"] = df["LapTime"].apply(timedelta_to_seconds)

        train_pits = pd.concat(past_pits, ignore_index=True) if past_pits else pd.DataFrame()
        cal_pit = summarize_pit_loss(train_pits).get("calibrated_green_pit_loss_s", BASELINE_PIT_LOSS_S)

        max_lap = int(df["LapNumber"].max())
        finishers = df.groupby("Driver")["LapNumber"].max()
        for drv in finishers[finishers == max_lap].index.tolist()[:5]:
            for cand in candidates:
                res = predict_v2_candidate(df, drv, 15, candidate=cand, calibrated_pit_loss_s=cal_pit, empirical_slope_s_per_lap=0.0)
                if "error" in res:
                    continue
                iv = compute_empirical_interval(res["predicted_s"], past_residuals[cand])
                covered = iv["low_s"] <= res["actual_s"] <= iv["high_s"]
                err_rows.append({"GrandPrix": r["event_name"], "Driver": drv, "Candidate": cand, "SignedError_s": res["signed_error_s"], "AbsError_s": abs(res["signed_error_s"])})
                cov_rows.append({"GrandPrix": r["event_name"], "Driver": drv, "Candidate": cand, "Width_s": round(iv["high_s"] - iv["low_s"], 3), "Covered": covered, "Experimental": iv["experimental"]})

        # Update past_pits and past_residuals AFTER evaluating this race
        pits = extract_pit_events(df, event_name=ev)
        if not pits.empty:
            past_pits.append(pits)
        for cand in candidates:
            sub = [row["SignedError_s"] for row in err_rows if row["GrandPrix"] == r["event_name"] and row["Candidate"] == cand]
            past_residuals[cand].extend(sub)

    err_df = pd.DataFrame(err_rows)
    cov_df = pd.DataFrame(cov_rows)
    err_df.to_csv(out_dir / "model_v2_race_errors.csv", index=False)
    cov_df.to_csv(out_dir / "model_v2_coverage.csv", index=False)

    comp_rows = []
    for cand in candidates:
        a = err_df[err_df["Candidate"] == cand]["SignedError_s"].to_numpy()
        c_sub = cov_df[cov_df["Candidate"] == cand]
        comp_rows.append({
            "Candidate": cand,
            "MAE_s": round(float(np.mean(np.abs(a))), 3),
            "RMSE_s": round(float(np.sqrt(np.mean(a ** 2))), 3),
            "Bias_s": round(float(np.mean(a)), 3),
            "MedianAE_s": round(float(np.median(np.abs(a))), 3),
            "Coverage_pct": round(float(c_sub["Covered"].mean() * 100.0), 1),
            "AvgWidth_s": round(float(c_sub["Width_s"].mean()), 1),
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "model_v2_comparison.csv", index=False)
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()

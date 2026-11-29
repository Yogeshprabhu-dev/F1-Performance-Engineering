"""Run pit-loss, tyre degradation, and out-of-sample race reconstruction calibration."""

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd

from src.strategy.calibration.pit_loss import extract_pit_events, summarize_pit_loss
from src.strategy.calibration.tyre_calibration import calibrate_tyre_degradation
from src.strategy.calibration.reconstruction import evaluate_out_of_sample_races


def main() -> None:
    m = pd.read_csv("data/manifests/season_collection_manifest.csv")
    races = m[m["session_name"] == "Race"].reset_index(drop=True)

    all_pits = []
    all_laps = []
    for _, r in races.iterrows():
        df = pd.read_csv(r["laps_file"])
        ev = f"{int(r['season'])}_{r['event_name']}"
        pits = extract_pit_events(df, event_name=ev)
        if not pits.empty:
            all_pits.append(pits)
        all_laps.append(df)

    pit_df = pd.concat(all_pits, ignore_index=True)
    laps_all = pd.concat(all_laps, ignore_index=True)

    pit_summary = summarize_pit_loss(pit_df)
    tyre_summary = calibrate_tyre_degradation(laps_all)
    oos_summary = evaluate_out_of_sample_races(races, prediction_lap=15, max_races=12)

    out = {
        "total_races_inspected": len(races),
        "pit_loss_calibration": pit_summary,
        "tyre_degradation_calibration": tyre_summary,
        "out_of_sample_validation": oos_summary,
    }
    out_dir = Path("reports/strategy_validation")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calibration_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pit_df.to_csv(out_dir / "calibrated_pit_events.csv", index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

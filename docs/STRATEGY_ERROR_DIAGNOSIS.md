# Strategy Error Diagnosis

## 1. Train/Test Overlap Audit (`reports/strategy_validation/train_test_overlap_audit.csv`)
- **48-Race Global Calibration**: All 12 test races were included in the global 48-race descriptive summary (`calibration_summary.json`).
- **Leave-One-Event-Out & Rolling Chronological**: `evaluate_out_of_sample_races()` excluded the test event from `train_pits`, and `investigate_strategy_errors.py` enforced strict chronological ordering (`preceding_races_available_for_chronological = 0..11`).

## 2. Root Cause of `+66.494s` Bias & `138.549s` MAE
- `reconstruct_race_chronological()` projected remaining laps using `[StintPlan("MEDIUM", rem_laps)]` with `compound_offset = +0.4s` and `deg_per_lap = +0.05 s/lap` on top of `LapNumber <= 15` heavy-fuel median pace.
- Over ~42 remaining laps, `+0.4s` + `0.05 * (age - 1)` adds ~`+61s` of artificial slowdown, explaining almost the entire `+66.494s` positive bias.
- **Baseline Comparison (`reports/strategy_validation/baseline_comparison.csv`)**:
  - `Calibrated_Chronological`: `MAE = 138.549s`, `RMSE = 169.166s`, `Bias = +66.494s`, `MedianAE = 113.123s`
  - `Simple_Pace_Only` (no deg/offset): `MAE = 106.793s`, `RMSE = 141.546s`, `Bias = -5.164s`, `MedianAE = 64.257s`

## 3. Uncertainty Coverage (`reports/strategy_validation/uncertainty_coverage.csv`)
- **90% Monte Carlo Interval**: Actual coverage = **`3.3%`**, Average width = **`35.1s`**.
- **Cause**: Perturbing only base pace (`±0.25s`) and pit loss (`±1.5s`) underestimates real-race variance from Safety Cars, VSCs, red flags, and fuel burn.

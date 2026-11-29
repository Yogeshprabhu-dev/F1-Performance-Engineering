# Chronological Validation

- **Protocol**: Rolling chronological event-based validation (`scripts/investigate_strategy_errors.py`) across the first 12 Race sessions of 2024.
- **Leakage Prevention**: For test race `i`, only preceding races `0 .. i-1` are used to fit pit-loss parameters; Race 0 (Bahrain) falls back to `BASELINE_PIT_LOSS_S = 22.0s`. Predictions at `prediction_lap = 15` use only `LapNumber <= 15`.
- **Generated Reports** (`reports/strategy_validation/`):
  - `train_test_overlap_audit.csv`
  - `race_level_prediction_errors.csv`
  - `error_by_race.csv`
  - `error_by_driver.csv`
  - `baseline_comparison.csv`
  - `uncertainty_coverage.csv`

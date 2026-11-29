# Strategy Calibration Methods

- **Pit-Loss Estimation** (`src/strategy/calibration/pit_loss.py`): Separates `PitTransit_s` (`PitOutTime_next - PitInTime_in`) from `TotalPitLoss_s` (`(in_lap + out_lap) - 2 * driver_clean_median`), filtering invalid/outlier events (`10s <= transit <= 45s`, `5s <= loss <= 50s`) and classifying by `TrackStatus` (`GREEN`, `SC`, `VSC`, `RED`).
- **Tyre Degradation** (`src/strategy/calibration/tyre_calibration.py`): Green-flag stint linear slopes (`TyreLife -> LapTimeSeconds`, `min_stint_laps=5`) with explicit `fuel_corrected=False`.
- **Chronological Reconstruction** (`src/strategy/calibration/reconstruction.py`): At `prediction_lap = t`, uses only `LapNumber <= t` to prevent look-ahead leakage.
- **Uncertainty** (`src/strategy/calibration/uncertainty.py`): 200-run Monte Carlo over empirical pit-loss and base-pace perturbations.

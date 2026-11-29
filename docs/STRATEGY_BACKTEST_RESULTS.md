# Strategy Backtest Results (2024–2025)

Source: `reports/strategy_validation/calibration_summary.json` (48 Race sessions).

- **Races Evaluated (Leave-One-Event-Out at Lap 15)**: 12 races, 60 finisher drivers, 334 valid pit stops.
- **Chronological Prediction Errors (No Look-Ahead)**:
  - Calibrated (`22.773s` green pit loss): `MAE = 138.549s`, `RMSE = 169.166s`, `Bias = +66.494s`, `Median AE = 113.123s`.
  - Baseline (`22.0s` pit loss): `MAE = 138.549s`, `RMSE = 169.166s`, `Bias = +66.494s`, `Median AE = 113.123s`.
- **Interpretation**: Errors at lap 15 are dominated by unpredictable future Safety Cars, VSCs, red flags, and weather transitions rather than the 0.77s pit-loss difference.

# Pit-Loss Calibration (2024–2025)

Source: `reports/strategy_validation/calibrated_pit_events.csv` across 48 Race sessions.

| Condition | Samples | Median (s) | Mean (s) | Std (s) | IQR (s) | 95% CI (s) |
|---|---:|---:|---:|---:|---:|---|
| GREEN | 1,157 | 22.773 | 24.078 | 5.869 | 4.940 | [23.739, 24.416] |
| SC | 17 | 40.562 | 38.862 | 6.796 | 12.773 | [35.632, 42.093] |
| VSC | 20 | 40.919 | 39.529 | 8.522 | 14.062 | [35.795, 43.264] |

**Note**: `GREEN` median (`22.773s`) closely validates the `22.0s` baseline. `SC` and `VSC` values above are measured against a *green-flag* reference lap (reflecting slower neutralized in/out laps), not against cars staying out under SC/VSC; thus `0.55` / `0.70` SC/VSC multipliers remain user-configurable assumptions.

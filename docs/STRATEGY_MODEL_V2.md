# Strategy Model V2: Evidence-Based Calibration

- **Recommended Model**: `pace_only` (V2) — projects remaining laps using clean `LapNumber <= prediction_lap` median pace without unsupported `+0.4s` compound offsets or `+0.05 s/lap` degradation.
- **Preserved Models**: V1 Baseline (`22.0s` pit loss) and V1 Calibrated (`138.549s` MAE) remain intact.
- **Leakage Prevention**: All V2 parameters are fitted strictly on preceding races (`0 .. i-1`).

# Race Strategy Simulator Calibration Audit

## 1. Existing Simulator (`src/strategy/simulation/race_simulator.py`)
- **Formula**: `lap_time = base_lap_time_s + compound_offset_s + deg_per_lap_s * (tyre_age - 1)`
- **Baseline Assumptions**:
  - `pit_loss_s`: `22.0` s (user-configurable; not circuit-calibrated)
  - `sc_pit_loss_factor`: `0.55` (multiplier during Safety Car)
  - `vsc_pit_loss_factor`: `0.70` (multiplier during VSC)
  - `compound_offsets_s`: `{"SOFT": 0.0, "MEDIUM": 0.4, "HARD": 0.8, "INTERMEDIATE": 4.0, "WET": 8.0}`
  - `deg_per_lap_s`: `{"SOFT": 0.08, "MEDIUM": 0.05, "HARD": 0.03, ...}` (overridden by raw stint slopes when ≥4 laps exist)

## 2. Available Historical Data (2024–2025)
- **48 Race sessions** (24 in 2024, 24 in 2025) in `data/manifests/season_collection_manifest.csv`.
- **Source Columns in `lap_timing.csv`**: `PitInTime`, `PitOutTime`, `LapTime`, `LapNumber`, `Stint`, `Compound`, `TyreLife`, `TrackStatus`, `IsAccurate`, `Deleted`.
- **Key Distinctions**:
  1. **Pit-lane transit time** (`PitOutTime_next_lap - PitInTime_in_lap`) vs **Total race-time pit loss** (`(in_lap_time + out_lap_time) - 2 * clean_baseline_lap_time`): these are NOT interchangeable.
  2. **Fuel-load confounding**: No fuel-mass telemetry is available; raw stint lap-time slopes combine tyre degradation with fuel burn (~0.05–0.08 s/lap faster as fuel burns).
  3. **Look-ahead bias**: `extract_historical_race_context()` currently uses the entire race; chronological reconstruction must restrict inputs to `LapNumber <= current_lap`.

# Dashboard Feature Gap Audit

| Feature / Page | Backend | UI | Verified Functionality | Notes |
|---|---|---|---|---|
| Overview | COMPLETE | COMPLETE | VERIFIED | Summary cards & season bar chart from manifest |
| Live Timing | COMPLETE | COMPLETE | VERIFIED (Fallback) | `LATEST_AVAILABLE` fallback; live stream `BLOCKED` (no active session) |
| Live Replay | COMPLETE | COMPLETE | VERIFIED (Controller) | `LiveReplayController` tested; repo `.jsonl` recording `BLOCKED` (0 files) |
| Season Explorer | COMPLETE | COMPLETE | VERIFIED | Full 2024 & 2025 manifest (240 sessions) |
| Lap Comparison | COMPLETE | COMPLETE | VERIFIED | Any 2 drivers, same session, excluded-lap counts, lap chart |
| Driver Comparison | COMPLETE | COMPLETE | VERIFIED | Multi-driver (2+ or all), CSV export added |
| Telemetry Analysis | COMPLETE | COMPLETE | VERIFIED | Combined + 6 individual charts on Bahrain 2024 Q (`VER` vs `LEC`) |
| Track Map & Racing Line | COMPLETE | COMPLETE | VERIFIED | Connected circuit map, speed-colored line, 2-driver comparison |
| Corner, Braking & Accel Analysis | COMPLETE (Bahrain) | COMPLETE | VERIFIED (Bahrain 2024 Q) | Loads `corner_analysis/*.csv` & `corner_detection/*.csv`; other circuits unavailable |
| Tyre Performance | COMPLETE | COMPLETE | VERIFIED | Stint & degradation slopes with confounding caveat |
| Race Strategy Simulator (V2) | COMPLETE | COMPLETE | VERIFIED | Model V2 (`Pace-Only Recommended`), 1/2/3-stop, SC/VSC, calibration, circuit map |
| Race Conditions | COMPLETE | COMPLETE | VERIFIED | São Paulo 2024 audit (`reports/quality/2024_R21_complete_lap_context_audit.csv`) |
| ML & Model Evaluation | COMPLETE | COMPLETE | VERIFIED | Group-split MAE/RMSE vs baseline |
| Data Quality | COMPLETE | COMPLETE | VERIFIED | Manifest summary & health |

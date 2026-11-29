# F1 Performance Engineering

A data-driven Formula 1 performance engineering, telemetry analysis, tyre degradation, race strategy simulation, and machine-learning platform built on FastF1 (2024 & 2025 datasets).

## Architecture Overview
- `src/`: Core reusable modules (`data_collection/historical`, `data_collection/live`, `data_processing`, `validation`, `analysis`, `engineering`, `strategy/simulation`, `strategy/calibration`, `models/training`, `utils`).
- `dashboard/`: Interactive 13-page Streamlit platform ([platform_app.py](dashboard/platform_app.py)), shared data loader ([data_loader.py](dashboard/data_loader.py)), and legacy Bahrain Qualifying view ([app.py](dashboard/app.py)).
- `config/`: YAML configuration (`settings.yaml`, `seasons.yaml`, `data_schema.yaml`).
- `scripts/`: Collection, calibration, validation, and multi-circuit regression scripts.
- `tests/`: Automated `pytest` suite (**32 passing tests**).
- `docs/` & `reports/`: Audit reports, calibration methodology, and validation outputs.

## Windows Installation & Execution
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
- **Run CLI summary**: `.\venv\Scripts\python.exe main.py`
- **Launch Dashboard**: `.\venv\Scripts\streamlit.exe run dashboard/platform_app.py`
- **Run Test Suite**: `.\venv\Scripts\pytest.exe -v`

## Dashboard Screenshots
### Race Strategy Simulator (2024 Saudi Arabian Grand Prix — Race, VER)
![Race Strategy Simulator](docs/screenshots/race_strategy_simulator.png)

## Verified Capabilities & Known Limitations
- **Verified (2024 & 2025)**: Season Explorer (`240` sessions, `129,693` lap records), Lap Comparison, Multi-Driver Comparison, Tyre Performance, Race Strategy Simulator (Model V2 `pace_only` recommended), and CSV exports.
- **2025 Telemetry Limitation**: Per-driver `telemetry_all_drivers/` CSVs were collected for 2024 Race/Qualifying sessions, but are not present in `data/raw/2025/`.
- **Corner Analysis Coverage**: Processed corner & braking/acceleration CSVs are currently available only for `2024 Bahrain Grand Prix Qualifying`.
- **Live Timing & Replay**: `SignalRClient` and `LiveReplayController` are implemented and unit-tested, but live stream recording and `.jsonl` project-file replay remain **unverified/blocked** until an active F1 session is recorded.

## Data-Source Acknowledgements
- Historical timing, telemetry, weather, and race-control data are sourced via [FastF1](https://github.com/theOehrly/Fast-F1).

# Project Audit — F1 Performance Engineering

## 1. Executive Summary
- **Repository**: `c:\F1-Performance-Engineering` (not yet initialized as a Git repository).
- **Python Environment**: `venv/` with Python 3.10.11, `pytest 9.2.0`, `fastf1==3.9.2`, `pandas`, `numpy`, `scipy`, `pyarrow`, `matplotlib`, `plotly`, `streamlit`, `pyyaml`, `pandera`, `tqdm`.
- **Data Baseline Verified**:
  - `data/manifests/season_collection_manifest.csv` records **240 sessions** (`SUCCESS`: 240):
    - **2024**: 120 sessions, **64,041** lap records
    - **2025**: 120 sessions, **65,652** lap records
    - **Total**: 240 sessions, **129,693** lap records
- **Architecture State**:
  - Most `src/` modules are 0-byte placeholders; core logic currently lives in ~80+ standalone scripts under `scripts/`.
  - `dashboard/app.py` (34,855 bytes) is functional for a hardcoded Bahrain 2024 Qualifying VER/LEC comparison, not yet generalized to all drivers/seasons/modules.
  - `tests/` is empty; running `pytest` fails during collection of `scripts/test_environment.py` with `ModuleNotFoundError: No module named 'src'`.
  - `README.md`, `main.py`, `docs/architecture.md`, `docs/data_dictionary.md`, `docs/methodology.md` are 0 bytes.

## 2. Configuration & Dependencies
- `config/settings.yaml`: Defines paths (`data/raw`, `data/processed`, `data/cache`, `data/manifests`, `data/external`, `reports`, `reports/logs`), Parquet/snappy storage, FastF1 cache (`data/cache/fastf1`), UTC timezone, and validation flags.
- `config/seasons.yaml`: Configures 2024 and 2025 seasons and session types (`FP1`, `FP2`, `FP3`, `Q`, `SQ`, `S`, `R`).
- `config/data_schema.yaml`: Present.
- `requirements.txt` & `requirements-lock.txt`: Present.

## 3. Immediate Priorities
1. Fix `pytest` discovery (`pytest.ini` / `tests/` structure) and `src` importability.
2. Preserve all existing `data/raw`, `data/processed`, `data/manifests`, and `reports/` outputs.
3. Systematically implement `src/` modules, `tests/`, `strategy/`, `models/`, `live` architecture, and generalize `dashboard/app.py`.

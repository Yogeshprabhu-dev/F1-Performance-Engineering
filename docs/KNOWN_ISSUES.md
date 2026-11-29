# Known Issues

1. **Pytest collection failure**: Running `pytest` without `PYTHONPATH=.` fails on `scripts/test_environment.py` with `ModuleNotFoundError: No module named 'src'`.
2. **Empty `src/` placeholders**: 23 of 28 files in `src/` are 0 bytes; reusable logic is currently trapped in `scripts/`.
3. **Hardcoded Dashboard**: `dashboard/app.py` is hardcoded to `2024`, `Bahrain`, `Qualifying`, `VER / LEC` and lacks multi-driver, multi-season, strategy, ML, and live-status views.
4. **São Paulo 2024 Interruption Timeline**: 5 of 500 usable non-standard sectors (`GAS` lap 32 S1/S2, `LEC` lap 40 S1, `BOT` lap 42 S2/S3) have one unavailable UTC timestamp and must be marked `TIMESTAMP_UNAVAILABLE` without fabrication.
5. **No Git repository**: `.git` is not initialized yet.
6. **Empty Documentation**: `README.md`, `main.py`, `docs/architecture.md`, `docs/data_dictionary.md`, `docs/methodology.md` are 0 bytes.

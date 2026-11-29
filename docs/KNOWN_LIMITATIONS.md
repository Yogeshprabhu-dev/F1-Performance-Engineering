# Known Limitations

1. **Live Timing Recording**: `fastf1.livetiming.client.SignalRClient` is available, but live stream recording could not be verified without an active F1 session. `src/data_collection/live/live_status.py` provides explicit mode resolution and historical fallback (`LATEST_AVAILABLE`).
2. **Legacy 0-Byte Placeholders**: 28 original 0-byte placeholder files remain in `src/` (preserved per non-deletion rules).
3. **Dashboard Headless Probe**: `Invoke-WebRequest http://localhost:8501` timed out after 5s; manual browser verification (`.\venv\Scripts\streamlit.exe run dashboard/platform_app.py`) is recommended.
4. **Git Repository**: `.git` is not initialized yet.
5. **Clean Venv Install**: Tested in existing `venv` (Python 3.10.11); a fresh `pip install -r requirements.txt` in a brand-new venv was not executed.

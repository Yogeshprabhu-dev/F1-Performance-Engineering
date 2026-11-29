# Live Data Architecture

## 1. Provider & Access Method
- **Historical / Post-Session Data**: `fastf1==3.9.2` historical session loader (`fastf1.get_session(...).load()`), backed by local cache (`data/cache/fastf1`) and validated Parquet/CSV datasets (`data/processed/`, `data/manifests/`).
- **Live Timing Interface**: FastF1's `SignalRClient` (`fastf1.livetiming.client`) is a separate live-stream recorder. FastF1's historical loader is **not** a live streaming service.

## 2. Data Modes
The platform enforces four explicit modes via `src/data_collection/live/live_status.py`:
- `LIVE`: Active live timing stream (`is_live=True`).
- `LATEST_AVAILABLE`: Automatic fallback to the latest validated local dataset (`is_live=False`, clearly labeled as historical/delayed).
- `HISTORICAL`: Explicit historical season/event selection (`is_live=False`).
- `OFFLINE_CACHE`: Local cache only when network is unavailable.

## 3. Limitations & Fallback
- Live timing is only available during active F1 sessions when a permitted SignalR stream is running.
- When live data is unavailable, the system **never** fabricates live status or presents historical data as live.

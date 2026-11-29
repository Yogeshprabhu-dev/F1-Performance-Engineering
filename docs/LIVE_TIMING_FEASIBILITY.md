# Live Timing Feasibility Report

- **Installed FastF1**: `3.9.2`
- **Interface**: `fastf1.livetiming.client.SignalRClient(filename, filemode='w', debug=False, timeout=60, logger=None, no_auth=False)`
- **Finding**: `SignalRClient` saves raw SignalR messages to disk without postprocessing; it is **not** a real-time analytical parser.
- **Architecture**: A dedicated `stream_parser.py` + `state_manager.py` + `reconnect_manager.py` + `replay_client.py` is required to parse incoming messages, maintain live state, detect staleness, and support `LIVE_REPLAY` testing.
- **Current Live Verification Status**: **BLOCKED** (no active F1 session / live SignalR stream available at this time).

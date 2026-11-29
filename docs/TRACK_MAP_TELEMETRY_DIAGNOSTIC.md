# Track Map & Telemetry Diagnostic

## 1. Root Causes Identified
1. **Telemetry Analysis rendered no charts**:
   - `VER_car_data.csv` (`(345, 10)`) contains `['Date', 'RPM', 'Speed', 'nGear', 'Throttle', 'Brake', 'DRS', 'Source', 'Time', 'SessionTime']` — **it does not have a `Distance` column**.
   - `align_telemetry_by_distance()` returned an empty DataFrame whenever `Distance` was missing, causing all telemetry charts to be skipped.
   - **Fix**: Compute `Distance` (meters) chronologically from `Speed` (km/h) and `Time` (`dt * Speed / 3.6`) when `Distance` is absent.
2. **Track Map rendered sparse scattered points**:
   - `VER_position_data.csv` (`(355, 8)`) contains `['Date', 'Status', 'X', 'Y', 'Z', 'Source', 'Time', 'SessionTime']` with `X` in `[-578.0, 7498.0]` and `Y` in `[-3500.0, 8347.0]` (FastF1 circuit coordinates, where negative values are normal offsets from the circuit origin).
   - `platform_app.py` used `px.scatter(pos_df.iloc[::5], x="X", y="Y")`, which downsampled by 5x and drew unconnected dots instead of a chronologically sorted, continuous `go.Scatter(mode="lines")` racing line.
   - **Fix**: Sort chronologically by `Time`/`SessionTime`, filter invalid/NaN coordinates, connect consecutive samples with `go.Scatter(mode="lines")`, enforce `scaleanchor="x", scaleratio=1`, and merge `Speed` via `pd.merge_asof` on `Time` for speed-colored racing lines.

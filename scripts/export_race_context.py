from pathlib import Path
import fastf1
import pandas as pd
import json

YEAR = 2024
ROUND = 21
SESSION_TYPE = "R"

CACHE_DIR = "data/cache/fastf1"
OUTPUT_DIR = Path("data/processed/2024/race_context")

fastf1.Cache.enable_cache(CACHE_DIR)

session = fastf1.get_session(YEAR, ROUND, SESSION_TYPE)

print("Loading São Paulo 2024 Race...")
session.load(
    laps=True,
    telemetry=True,
    weather=False,
    messages=True
)

t0 = pd.Timestamp(session.t0_date)

rc = session.race_control_messages.copy()
ts = session.track_status.copy()

# Preserve source timestamps and add normalized timestamps.
rc["UTC_Time"] = pd.to_datetime(rc["Time"], errors="coerce")
ts["UTC_Time"] = t0 + ts["Time"]

# Add session identification.
for df in (rc, ts):
    df["Year"] = YEAR
    df["RoundNumber"] = ROUND
    df["SessionType"] = SESSION_TYPE
    df["SessionT0Date"] = t0

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Export race-control messages.
rc_csv = OUTPUT_DIR / "2024_R21_R_race_control.csv"
rc_parquet = OUTPUT_DIR / "2024_R21_R_race_control.parquet"

rc.to_csv(rc_csv, index=False)
rc.to_parquet(rc_parquet, index=False)

# Export track-status transitions.
ts_csv = OUTPUT_DIR / "2024_R21_R_track_status.csv"
ts_parquet = OUTPUT_DIR / "2024_R21_R_track_status.parquet"

ts.to_csv(ts_csv, index=False)
ts.to_parquet(ts_parquet, index=False)

# Export metadata.
metadata = {
    "year": YEAR,
    "round": ROUND,
    "event": "São Paulo Grand Prix",
    "session": SESSION_TYPE,
    "session_t0_date": str(t0),
    "race_control_rows": len(rc),
    "track_status_rows": len(ts),
    "clock_conversion": "UTC_Time = session.t0_date + session-relative Time",
    "source": "FastF1 local cache",
    "status": "EXPORTED_NOT_YET_JOINED"
}

metadata_path = OUTPUT_DIR / "2024_R21_R_metadata.json"
metadata_path.write_text(json.dumps(metadata, indent=4), encoding="utf-8")

print("\n========== EXPORT SUMMARY ==========")
print("Race-control rows:", len(rc))
print("Track-status rows:", len(ts))
print("Session T0:", t0)
print("\nFiles created:")
print(rc_csv)
print(rc_parquet)
print(ts_csv)
print(ts_parquet)
print(metadata_path)

print("\n========== VALIDATION ==========")
print("Race-control UTC missing:", rc["UTC_Time"].isna().sum())
print("Track-status UTC missing:", ts["UTC_Time"].isna().sum())
print("Race-control duplicate UTC:", rc["UTC_Time"].duplicated().sum())
print("Track-status duplicate UTC:", ts["UTC_Time"].duplicated().sum())

print("\nExport completed. Original datasets were not modified.")


from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

manifest_path = ROOT / "data/manifests/season_collection_manifest.csv"
quality_path = ROOT / "reports/quality/telemetry_quality_2024_v4_1.csv"

manifest = pd.read_csv(manifest_path)
quality = pd.read_csv(quality_path)

print("\n========== MANIFEST ==========")
print("Rows:", len(manifest))
print("Columns:", manifest.columns.tolist())

selected = manifest[
    (manifest["season"] == 2024)
    & (manifest["status"] == "SUCCESS")
]

print("\n========== SAMPLE SESSION ==========")
row = selected.iloc[0]

print("Event:", row["event_name"])
print("Session:", row["session_code"])
print("Lap file:", row["laps_file"])

lap_path = Path(row["laps_file"])

if lap_path.exists():
    laps = pd.read_csv(lap_path)

    print("\n========== LAP TIMING ==========")
    print("Rows:", len(laps))
    print("Columns:", laps.columns.tolist())
    print(laps.head(3).to_string(index=False))
else:
    print("Lap file not found:", lap_path)

session_dir = lap_path.parent.parent
telemetry_dir = session_dir / "telemetry_all_drivers"

metadata_path = telemetry_dir / "lap_metadata.csv"

if metadata_path.exists():
    metadata = pd.read_csv(metadata_path)

    print("\n========== TELEMETRY METADATA ==========")
    print("Rows:", len(metadata))
    print("Columns:", metadata.columns.tolist())
    print(metadata.head(3).to_string(index=False))

print("\n========== V4.1 QUALITY REPORT ==========")
print("Rows:", len(quality))
print("Columns:", quality.columns.tolist())
print(quality.head(3).to_string(index=False))

print("\n========== INSPECTION COMPLETE ==========")

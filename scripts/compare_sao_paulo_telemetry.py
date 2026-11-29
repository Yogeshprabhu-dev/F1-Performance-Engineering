
from pathlib import Path
import pandas as pd

DATA_DIR = (
    Path("data/raw/2024")
    / "21_são_paulo_grand_prix"
    / "race"
    / "telemetry_all_drivers"
    / "car"
)

rows = []

for file in sorted(DATA_DIR.glob("*_car_data_distance.csv")):
    df = pd.read_csv(file)

    if df.empty or not {"Time", "Distance"}.issubset(df.columns):
        continue

    time = pd.to_timedelta(
        df["Time"], errors="coerce"
    ).dt.total_seconds()

    distance = pd.to_numeric(
        df["Distance"], errors="coerce"
    ).dropna()

    if distance.empty or time.notna().sum() == 0:
        continue

    rows.append({
        "driver": file.name.split("_")[0],
        "samples": len(df),
        "first_time_s": round(time.min(), 3),
        "last_time_s": round(time.max(), 3),
        "first_distance_m": round(distance.iloc[0], 3),
        "final_distance_m": round(distance.iloc[-1], 3),
        "distance_span_m": round(
            distance.max() - distance.min(), 3
        ),
    })

result = pd.DataFrame(rows)

print("\nSAO PAULO GP 2024 RACE TELEMETRY COMPARISON")
print("=" * 100)
print(result.to_string(index=False))

print("\nDRIVER COUNT:", len(result))

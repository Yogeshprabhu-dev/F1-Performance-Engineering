
from pathlib import Path
import pandas as pd

BASE = (
    Path("data/raw/2024")
    / "21_são_paulo_grand_prix"
    / "race"
    / "telemetry_all_drivers"
)

files = {
    "PIA Car": BASE / "car" / "PIA_car_data.csv",
    "PIA Position": BASE / "position" / "PIA_position_data.csv",
    "ALO Car": BASE / "car" / "ALO_car_data.csv",
    "ALO Position": BASE / "position" / "ALO_position_data.csv",
}

for name, path in files.items():
    print(f"\n{'=' * 65}")
    print(name)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        continue

    df = pd.read_csv(path)

    print("Samples:", len(df))

    if "Time" in df.columns:
        t = pd.to_timedelta(
            df["Time"], errors="coerce"
        ).dt.total_seconds().dropna()

        if not t.empty:
            print("First time:", round(t.min(), 3))
            print("Last time:", round(t.max(), 3))

    if {"X", "Y"}.issubset(df.columns):
        x = pd.to_numeric(df["X"], errors="coerce")
        y = pd.to_numeric(df["Y"], errors="coerce")

        valid = x.notna() & y.notna()

        print("Unique X/Y positions:", len(
            df.loc[valid, ["X", "Y"]].drop_duplicates()
        ))
        print("First 5 coordinates:")
        print(df.loc[valid, ["X", "Y"]].head().to_string(index=False))
        print("Last 5 coordinates:")
        print(df.loc[valid, ["X", "Y"]].tail().to_string(index=False))


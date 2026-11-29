
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "yellow_exposure": (
        ROOT / "reports/analysis/"
        "2024_R21_yellow_exposure_records.csv"
    ),
    "all_lap_context": (
        ROOT / "data/processed/2024/race_context/"
        "2024_R21_R_all_lap_context.csv"
    ),
    "race_control": (
        ROOT / "data/processed/2024/race_context/"
        "2024_R21_R_race_control.csv"
    ),
    "track_status": (
        ROOT / "data/processed/2024/race_context/"
        "2024_R21_R_track_status.csv"
    ),
}

KEYWORDS = [
    "driver",
    "lap",
    "sector",
    "time",
    "yellow",
    "status",
    "flag",
    "safety",
    "sc",
    "vsc",
    "red",
    "restart",
    "compound",
    "stint",
    "exposure",
    "message",
    "category",
    "track",
    "race",
]


def inspect_file(name, path):

    print("\n" + "=" * 85)
    print("FILE:", name)
    print("=" * 85)

    if not path.exists():
        print("NOT FOUND:", path)
        return

    df = pd.read_csv(path, low_memory=False)

    print("Path:", path)
    print("Shape:", df.shape)

    print("\nALL COLUMNS")

    for index, column in enumerate(df.columns, start=1):
        print(f"{index:03d}. {column} [{df[column].dtype}]")

    print("\nRELEVANT COLUMNS")

    relevant = [
        column
        for column in df.columns
        if any(keyword in column.lower() for keyword in KEYWORDS)
    ]

    for column in relevant:
        print(
            f"{column}: "
            f"missing={df[column].isna().sum()}, "
            f"unique={df[column].nunique(dropna=True)}"
        )

    print("\nSAMPLE RECORDS")

    if not df.empty:
        print(
            df[relevant].head(5).to_string(index=False)
        )

    print("\nCOMPLETED:", name)


def main():

    print("SÃO PAULO 2024 RACE-PERIOD DATA INSPECTION")

    for name, path in FILES.items():
        inspect_file(name, path)

    print("\n" + "=" * 85)
    print("INSPECTION COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()


import json
import pandas as pd

from src.utils.file_manager import ROOT
from src.utils.logger import setup_logger


def main():
    logger = setup_logger("telemetry_inspection")

    base = (
        ROOT / "data" / "processed" / "2024"
        / "01_Bahrain_Grand_Prix"
        / "Qualifying" / "telemetry"
    )

    drivers = ["VER", "LEC"]
    report = {}

    for driver in drivers:
        file_path = base / f"{driver}_car_data_distance.csv"

        logger.info("Inspecting %s telemetry", driver)

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        df = pd.read_csv(file_path)

        print(f"\n========== {driver} TELEMETRY ==========\n")
        print("Rows:", len(df))
        print("Columns:", list(df.columns))

        print("\nData types:")
        print(df.dtypes.to_string())

        print("\nMissing values:")
        print(df.isna().sum().to_string())

        print("\nFirst five records:")
        print(df.head().to_string(index=False))

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns

        statistics = {}

        for column in numeric_columns:
            statistics[column] = {
                "minimum": float(df[column].min())
                if df[column].notna().any() else None,
                "maximum": float(df[column].max())
                if df[column].notna().any() else None,
                "mean": float(df[column].mean())
                if df[column].notna().any() else None
            }

        distance_info = {}

        if "Distance" in df.columns:
            distance = df["Distance"].dropna()

            distance_info = {
                "minimum_m": float(distance.min()),
                "maximum_m": float(distance.max()),
                "monotonically_increasing": bool(
                    distance.is_monotonic_increasing
                )
            }

        time_info = {}

        if "Time" in df.columns:
            time = pd.to_timedelta(
                df["Time"], errors="coerce"
            ).dropna()

            intervals = time.diff().dt.total_seconds().dropna()

            time_info = {
                "median_sample_interval_seconds": (
                    float(intervals.median())
                    if not intervals.empty else None
                ),
                "minimum_sample_interval_seconds": (
                    float(intervals.min())
                    if not intervals.empty else None
                ),
                "maximum_sample_interval_seconds": (
                    float(intervals.max())
                    if not intervals.empty else None
                )
            }

        report[driver] = {
            "rows": int(len(df)),
            "columns": list(df.columns),
            "missing_values": {
                key: int(value)
                for key, value in df.isna().sum().items()
            },
            "numeric_statistics": statistics,
            "distance": distance_info,
            "sampling": time_info
        }

    report_path = base / "telemetry_quality_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    logger.info("Telemetry quality report saved: %s", report_path)
    logger.info("Telemetry inspection completed")


if __name__ == "__main__":
    main()

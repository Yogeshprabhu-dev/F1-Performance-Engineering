
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SECTOR_FILE = (
    ROOT / "reports/analysis/"
    / "2024_R21_all_lap_sector_conditions.csv"
)

RACE_CONTROL_FILE = (
    ROOT / "data/processed/2024/race_context/"
    / "2024_R21_R_race_control.csv"
)

OUTPUT_FILE = (
    ROOT / "reports/analysis/"
    / "2024_R21_chequered_flag_validation.csv"
)


def to_bool(value):
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {
        "true", "1", "yes"
    }


def main():
    sectors = pd.read_csv(SECTOR_FILE)
    control = pd.read_csv(RACE_CONTROL_FILE)

    control["UTC_Time"] = pd.to_datetime(
        control["UTC_Time"],
        utc=True,
        errors="coerce",
    )

    flag_rows = control[
        control["Message"].astype(str)
        .str.contains("CHEQUERED FLAG", case=False, na=False)
    ]

    if flag_rows.empty:
        raise ValueError("Chequered flag event not found.")

    flag_time = flag_rows["UTC_Time"].min()

    print("CHEQUERED FLAG UTC:", flag_time)

    sectors["sector_start_utc"] = pd.to_datetime(
        sectors["sector_start_utc"],
        utc=True,
        errors="coerce",
    )

    sectors["sector_end_utc"] = pd.to_datetime(
        sectors["sector_end_utc"],
        utc=True,
        errors="coerce",
    )

    sectors["context_available"] = (
        sectors["context_available"].map(to_bool)
    )

    sectors["after_race"] = sectors["after_race"].map(to_bool)
    sectors["clipped_at_chequered"] = (
        sectors["clipped_at_chequered"].map(to_bool)
    )

    # Only sectors that started before the chequered flag
    # and have usable context are checked.
    valid = sectors[
        sectors["context_available"]
        & ~sectors["after_race"]
        & sectors["sector_start_utc"].notna()
        & sectors["sector_end_utc"].notna()
    ].copy()

    valid["effective_end_utc"] = valid[
        "sector_end_utc"
    ].where(
        valid["sector_end_utc"] <= flag_time,
        flag_time,
    )

    valid["expected_effective_duration_seconds"] = (
        valid["effective_end_utc"]
        - valid["sector_start_utc"]
    ).dt.total_seconds()

    valid["status_duration_sum_seconds"] = pd.to_numeric(
        valid["status_duration_sum_seconds"],
        errors="coerce",
    )

    valid["effective_duration_difference_seconds"] = (
        valid["status_duration_sum_seconds"]
        - valid["expected_effective_duration_seconds"]
    ).abs()

    # A 0.01-second tolerance accounts for stored precision.
    valid["duration_check"] = (
        valid["effective_duration_difference_seconds"] <= 0.01
    )

    valid.to_csv(OUTPUT_FILE, index=False)

    print("\nVALIDATION SUMMARY")
    print("------------------")
    print("Chequered flag:", flag_time)
    print("Records checked:", len(valid))
    print("Passed:", int(valid["duration_check"].sum()))
    print("Failed:", int((~valid["duration_check"]).sum()))

    print("\nCLIPPED SECTOR CHECKS")
    print(
        valid[valid["clipped_at_chequered"]][
            [
                "Driver",
                "LapNumber",
                "sector",
                "sector_duration_seconds",
                "expected_effective_duration_seconds",
                "status_duration_sum_seconds",
                "effective_duration_difference_seconds",
                "duration_check",
            ]
        ].to_string(index=False)
    )

    print("\nFAILED RECORDS")
    failed = valid[~valid["duration_check"]]

    if failed.empty:
        print("None")
    else:
        print(
            failed[
                [
                    "Driver",
                    "LapNumber",
                    "sector",
                    "expected_effective_duration_seconds",
                    "status_duration_sum_seconds",
                    "effective_duration_difference_seconds",
                ]
            ].to_string(index=False)
        )

    print("\nSaved:", OUTPUT_FILE)

    if not failed.empty:
        raise RuntimeError(
            "Effective-duration validation failed."
        )

    print("\nOVERALL: PASS")


if __name__ == "__main__":
    main()


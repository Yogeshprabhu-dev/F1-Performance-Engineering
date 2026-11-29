
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SECTOR_FILE = (
    ROOT / "reports/analysis/"
    / "2024_R21_all_lap_sector_conditions.csv"
)

LAP_FILE = (
    ROOT / "data/processed/2024/race_context/"
    / "2024_R21_R_all_lap_context.csv"
)

RACE_CONTROL_FILE = (
    ROOT / "data/processed/2024/race_context/"
    / "2024_R21_R_race_control.csv"
)

OUTPUT_DIR = ROOT / "reports/analysis"

OUTPUT_FILE = (
    OUTPUT_DIR / "2024_R21_race_interruption_timeline.csv"
)

EVENT_OUTPUT = (
    OUTPUT_DIR / "2024_R21_race_interruption_event_matches.csv"
)

REASON_COLUMNS = [
    "Driver",
    "LapNumber",
    "is_accurate_flag",
    "is_deleted_flag",
    "is_pit_entry_or_exit_lap",
    "lap_time_available",
]


def to_bool(series):
    return series.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes"]
    )


def exclusion_reason(row):
    reasons = []

    if not row["is_accurate_flag"]:
        reasons.append("INACCURATE")
    if row["is_deleted_flag"]:
        reasons.append("DELETED")
    if row["is_pit_entry_or_exit_lap"]:
        reasons.append("PIT_ENTRY_EXIT")
    if not row["lap_time_available"]:
        reasons.append("MISSING_LAP_TIME")

    return "+".join(reasons) if reasons else "OTHER"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading source files...")

    sectors = pd.read_csv(SECTOR_FILE)
    laps = pd.read_csv(LAP_FILE)
    race_control = pd.read_csv(RACE_CONTROL_FILE)

    # -------------------------------------------------
    # 1. Rebuild exclusion reasons from original laps
    # -------------------------------------------------
    missing = [
        col for col in REASON_COLUMNS
        if col not in laps.columns
    ]

    if missing:
        raise ValueError(
            f"Missing exclusion columns in lap context: {missing}"
        )

    reasons = laps[REASON_COLUMNS].copy()

    for col in REASON_COLUMNS[2:]:
        reasons[col] = to_bool(reasons[col])

    reasons["exclusion_reason"] = reasons.apply(
        exclusion_reason, axis=1
    )

    # -------------------------------------------------
    # 2. Select usable non-standard sectors
    # -------------------------------------------------
    bool_columns = [
        "standard_lap_eligible",
        "context_available",
        "context_status_complete",
        "after_race",
        "clipped_at_chequered",
        "has_yellow",
        "has_safety_car",
        "has_red_flag",
        "has_vsc",
    ]

    for col in bool_columns:
        sectors[col] = to_bool(sectors[col])

    sectors["sector_start_utc"] = pd.to_datetime(
        sectors["sector_start_utc"], utc=True, errors="coerce"
    )
    sectors["sector_end_utc"] = pd.to_datetime(
        sectors["sector_end_utc"], utc=True, errors="coerce"
    )

    sectors["sector_duration_seconds"] = pd.to_numeric(
        sectors["sector_duration_seconds"], errors="coerce"
    )

    usable = sectors[
        ~sectors["standard_lap_eligible"]
        & sectors["context_available"]
        & sectors["context_status_complete"]
        & ~sectors["after_race"]
        & ~sectors["clipped_at_chequered"]
        & sectors["sector_duration_seconds"].gt(0)
        & sectors["sector_start_utc"].notna()
        & sectors["sector_end_utc"].notna()
    ].copy()

    # -------------------------------------------------
    # 3. Attach exclusion reasons
    # -------------------------------------------------
    usable = usable.merge(
        reasons[
            ["Driver", "LapNumber", "exclusion_reason"]
        ],
        on=["Driver", "LapNumber"],
        how="left",
        validate="many_to_one",
    )

    if usable["exclusion_reason"].isna().any():
        raise ValueError(
            "Some sectors could not be matched to exclusion reasons."
        )

    # -------------------------------------------------
    # 4. Load race-control events
    # -------------------------------------------------
    race_control["UTC_Time"] = pd.to_datetime(
        race_control["UTC_Time"], utc=True, errors="coerce"
    )

    race_control = race_control[
        race_control["UTC_Time"].notna()
    ].copy()

    race_control["Message"] = (
        race_control["Message"].fillna("").astype(str)
    )
    race_control["Category"] = (
        race_control["Category"].fillna("").astype(str)
    )

    race_control = race_control.sort_values("UTC_Time")

    # -------------------------------------------------
    # 5. Match events occurring inside each sector
    # -------------------------------------------------
    event_rows = []

    for index, sector in usable.iterrows():
        start = sector["sector_start_utc"]
        end = sector["sector_end_utc"]

        matched = race_control[
            race_control["UTC_Time"].between(
                start, end, inclusive="both"
            )
        ]

        for _, event in matched.iterrows():
            event_rows.append({
                "Driver": sector["Driver"],
                "LapNumber": sector["LapNumber"],
                "sector": sector["sector"],
                "sector_start_utc": start,
                "sector_end_utc": end,
                "event_utc": event["UTC_Time"],
                "event_category": event["Category"],
                "event_message": event["Message"],
                "event_flag": event.get("Flag"),
                "event_status": event.get("Status"),
                "event_scope": event.get("Scope"),
                "event_lap": event.get("Lap"),
            })

    event_matches = pd.DataFrame(event_rows)

    # -------------------------------------------------
    # 6. Summarize matched events per sector
    # -------------------------------------------------
    if not event_matches.empty:
        event_summary = (
            event_matches.groupby(
                ["Driver", "LapNumber", "sector"],
                as_index=False
            )
            .agg(
                race_control_event_count=("event_message", "size"),
                race_control_categories=(
                    "event_category",
                    lambda x: " | ".join(
                        sorted(set(x.astype(str)))
                    )
                ),
                race_control_messages=(
                    "event_message",
                    lambda x: " || ".join(x.astype(str))
                ),
                race_control_event_times=(
                    "event_utc",
                    lambda x: " | ".join(
                        t.isoformat() for t in x
                    )
                ),
            )
        )
    else:
        event_summary = pd.DataFrame(columns=[
            "Driver",
            "LapNumber",
            "sector",
            "race_control_event_count",
            "race_control_categories",
            "race_control_messages",
            "race_control_event_times",
        ])

    timeline = usable.merge(
        event_summary,
        on=["Driver", "LapNumber", "sector"],
        how="left",
        validate="one_to_one",
    )

    timeline["race_control_event_count"] = (
        timeline["race_control_event_count"]
        .fillna(0)
        .astype(int)
    )

    for col in [
        "race_control_categories",
        "race_control_messages",
        "race_control_event_times",
    ]:
        timeline[col] = timeline[col].fillna("")

    # -------------------------------------------------
    # 7. Add readable condition labels
    # -------------------------------------------------
    def condition_label(row):
        labels = []

        if row["has_yellow"]:
            labels.append("YELLOW")
        if row["has_safety_car"]:
            labels.append("SAFETY_CAR")
        if row["has_red_flag"]:
            labels.append("RED_FLAG")
        if row["has_vsc"]:
            labels.append("VSC")

        return "+".join(labels) if labels else "NO_INTERRUPTION"

    timeline["condition_label"] = timeline.apply(
        condition_label, axis=1
    )

    # -------------------------------------------------
    # 8. Organize columns and save
    # -------------------------------------------------
    preferred = [
        "Driver",
        "LapNumber",
        "sector",
        "sector_start_utc",
        "sector_end_utc",
        "sector_duration_seconds",
        "condition_label",
        "interruption_types",
        "has_yellow",
        "has_safety_car",
        "has_red_flag",
        "has_vsc",
        "status_1_seconds",
        "status_2_seconds",
        "status_4_seconds",
        "status_5_seconds",
        "status_6_seconds",
        "status_7_seconds",
        "exclusion_reason",
        "race_control_event_count",
        "race_control_categories",
        "race_control_messages",
        "race_control_event_times",
    ]

    preferred = [
        col for col in preferred if col in timeline.columns
    ]

    timeline = timeline.sort_values(
        ["sector_start_utc", "Driver", "LapNumber", "sector"]
    )

    timeline.to_csv(OUTPUT_FILE, index=False)
    event_matches.to_csv(EVENT_OUTPUT, index=False)

    # -------------------------------------------------
    # 9. Validation
    # -------------------------------------------------
    print("\n========== TIMELINE VALIDATION ==========")
    print("Usable non-standard sectors:", len(usable))
    print("Timeline rows:", len(timeline))
    print("Unique drivers:", timeline["Driver"].nunique())
    print(
        "Duplicate sector keys:",
        timeline.duplicated(
            ["Driver", "LapNumber", "sector"]
        ).sum()
    )
    print(
        "Sectors with matched race-control events:",
        (timeline["race_control_event_count"] > 0).sum()
    )
    print(
        "Total matched race-control events:",
        len(event_matches)
    )

    print("\nCONDITION DISTRIBUTION")
    print(
        timeline["condition_label"]
        .value_counts()
        .to_string()
    )

    print("\nEXCLUSION REASON DISTRIBUTION")
    print(
        timeline["exclusion_reason"]
        .value_counts()
        .to_string()
    )

    print("\nSECTOR DISTRIBUTION")
    print(
        timeline["sector"].value_counts().sort_index().to_string()
    )

    assert len(usable) == 500, (
        f"Expected 500 usable sectors, got {len(usable)}"
    )
    assert len(timeline) == 500
    assert timeline.duplicated(
        ["Driver", "LapNumber", "sector"]
    ).sum() == 0

    print("\nVALIDATION: PASS")
    print("\nSaved timeline:")
    print(OUTPUT_FILE)
    print("\nSaved event matches:")
    print(EVENT_OUTPUT)


if __name__ == "__main__":
    main()


from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

ANALYSIS_FILE = (
    ROOT / "reports/analysis/"
    "2024_R21_yellow_exposure_records.csv"
)

CONTEXT_FILE = (
    ROOT / "data/processed/2024/race_context/"
    "2024_R21_R_all_lap_context.csv"
)

RACE_CONTROL_FILE = (
    ROOT / "data/processed/2024/race_context/"
    "2024_R21_R_race_control.csv"
)

TRACK_STATUS_FILE = (
    ROOT / "data/processed/2024/race_context/"
    "2024_R21_R_track_status.csv"
)

OUTPUT_DIR = ROOT / "reports/analysis"

STATUS_COLUMNS = [
    "status_1_seconds",
    "status_2_seconds",
    "status_4_seconds",
    "status_5_seconds",
    "status_6_seconds",
    "status_7_seconds",
]

STATUS_NAMES = {
    1: "CLEAR",
    2: "YELLOW",
    4: "SAFETY_CAR",
    5: "RED_FLAG",
    6: "VSC_DEPLOYED",
    7: "VSC_ENDING",
}

SECTOR_MAP = {
    "S1": "S1",
    "S2": "S2",
    "S3": "S3",
}


def load_inputs():

    for path in [
        ANALYSIS_FILE,
        CONTEXT_FILE,
        RACE_CONTROL_FILE,
        TRACK_STATUS_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    analysis = pd.read_csv(
        ANALYSIS_FILE,
        low_memory=False,
    )

    context = pd.read_csv(
        CONTEXT_FILE,
        low_memory=False,
    )

    race_control = pd.read_csv(
        RACE_CONTROL_FILE,
        low_memory=False,
    )

    track_status = pd.read_csv(
        TRACK_STATUS_FILE,
        low_memory=False,
    )

    return analysis, context, race_control, track_status


def prepare_context(context):

    context = context.copy()

    required = [
        "Driver",
        "LapNumber",
        "standard_lap_eligible",
        "S1_status_1_seconds",
        "S1_status_2_seconds",
        "S1_status_4_seconds",
        "S1_status_5_seconds",
        "S1_status_6_seconds",
        "S1_status_7_seconds",
        "S2_status_1_seconds",
        "S2_status_2_seconds",
        "S2_status_4_seconds",
        "S2_status_5_seconds",
        "S2_status_6_seconds",
        "S2_status_7_seconds",
        "S3_status_1_seconds",
        "S3_status_2_seconds",
        "S3_status_4_seconds",
        "S3_status_5_seconds",
        "S3_status_6_seconds",
        "S3_status_7_seconds",
        "S1_context_available",
        "S2_context_available",
        "S3_context_available",
        "S1_after_race",
        "S2_after_race",
        "S3_after_race",
        "S1_clipped_at_chequered",
        "S2_clipped_at_chequered",
        "S3_clipped_at_chequered",
    ]

    missing = [
        col for col in required
        if col not in context.columns
    ]

    if missing:
        raise ValueError(
            f"Missing context columns: {missing}"
        )

    context["LapNumber"] = pd.to_numeric(
        context["LapNumber"],
        errors="coerce",
    )

    context["Driver"] = context["Driver"].astype(str)

    if context.duplicated(
        ["Driver", "LapNumber"]
    ).any():
        raise ValueError(
            "Duplicate Driver + LapNumber keys in context."
        )

    return context


def join_sector_context(analysis, context):

    analysis = analysis.copy()

    analysis["Driver"] = analysis["Driver"].astype(str)

    analysis["LapNumber"] = pd.to_numeric(
        analysis["LapNumber"],
        errors="coerce",
    )

    analysis["sector"] = analysis["sector"].astype(str)

    analysis["sector"] = analysis["sector"].str.upper()

    if analysis.duplicated(
        ["Driver", "LapNumber", "sector"]
    ).any():
        raise ValueError(
            "Duplicate sector analysis keys detected."
        )

    # Build one context row per original lap.
    context_columns = [
        "Driver",
        "LapNumber",
        "standard_lap_eligible",
    ]

    for sector in ["S1", "S2", "S3"]:

        for status in [1, 2, 4, 5, 6, 7]:

            context_columns.append(
                f"{sector}_status_{status}_seconds"
            )

        context_columns.extend([
            f"{sector}_context_available",
            f"{sector}_after_race",
            f"{sector}_clipped_at_chequered",
        ])

    context_subset = context[context_columns].copy()

    context_subset = context_subset.rename(
        columns={
            col: col.replace("S1_", "context_S1_")
            .replace("S2_", "context_S2_")
            .replace("S3_", "context_S3_")
            for col in context_subset.columns
            if col not in ["Driver", "LapNumber"]
        }
    )

    merged = analysis.merge(
        context_subset,
        on=["Driver", "LapNumber"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched = int(
        (merged["_merge"] != "both").sum()
    )

    if unmatched:
        raise ValueError(
            f"{unmatched} sector records did not match context."
        )

    merged = merged.drop(columns="_merge")

    # Map the sector's status columns to generic names.
    for status in [1, 2, 4, 5, 6, 7]:

        merged[f"race_status_{status}_seconds"] = np.nan

        for sector in ["S1", "S2", "S3"]:

            mask = merged["sector"] == sector

            merged.loc[
                mask,
                f"race_status_{status}_seconds",
            ] = pd.to_numeric(
                merged.loc[
                    mask,
                    f"context_{sector}_status_{status}_seconds",
                ],
                errors="coerce",
            )

    for sector in ["S1", "S2", "S3"]:

        mask = merged["sector"] == sector

        merged.loc[
            mask,
            "context_available",
        ] = merged.loc[
            mask,
            f"context_{sector}_context_available",
        ].astype(bool)

        merged.loc[
            mask,
            "after_race",
        ] = merged.loc[
            mask,
            f"context_{sector}_after_race",
        ].astype(bool)

        merged.loc[
            mask,
            "clipped_at_chequered",
        ] = merged.loc[
            mask,
            f"context_{sector}_clipped_at_chequered",
        ].astype(bool)

    merged["context_available"] = (
        merged["context_available"].fillna(False).astype(bool)
    )

    merged["after_race"] = (
        merged["after_race"].fillna(False).astype(bool)
    )

    merged["clipped_at_chequered"] = (
        merged["clipped_at_chequered"].fillna(False).astype(bool)
    )

    return merged


def classify_periods(merged):

    df = merged.copy()

    # A missing status duration is not treated as zero.
    status_columns = {
        1: "race_status_1_seconds",
        2: "race_status_2_seconds",
        4: "race_status_4_seconds",
        5: "race_status_5_seconds",
        6: "race_status_6_seconds",
        7: "race_status_7_seconds",
    }

    for status, column in status_columns.items():

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df["context_status_complete"] = (
        df[list(status_columns.values())]
        .notna()
        .all(axis=1)
    )

    df["yellow_seconds_context"] = df[
        "race_status_2_seconds"
    ]

    df["sc_seconds"] = df[
        "race_status_4_seconds"
    ]

    df["red_flag_seconds"] = df[
        "race_status_5_seconds"
    ]

    df["vsc_deployed_seconds"] = df[
        "race_status_6_seconds"
    ]

    df["vsc_ending_seconds"] = df[
        "race_status_7_seconds"
    ]

    df["any_sc_exposure"] = (
        df["sc_seconds"] > 0
    )

    df["any_red_flag_exposure"] = (
        df["red_flag_seconds"] > 0
    )

    df["any_vsc_exposure"] = (
        (df["vsc_deployed_seconds"] > 0)
        | (df["vsc_ending_seconds"] > 0)
    )

    df["any_interruption_exposure"] = (
        df["any_sc_exposure"]
        | df["any_red_flag_exposure"]
        | df["any_vsc_exposure"]
    )

    df["any_yellow_exposure_context"] = (
        df["yellow_seconds_context"] > 0
    )

    df["interruption_type"] = "NONE"

    df.loc[
        df["any_sc_exposure"],
        "interruption_type",
    ] = "SAFETY_CAR"

    df.loc[
        df["any_red_flag_exposure"],
        "interruption_type",
    ] = "RED_FLAG"

    df.loc[
        df["any_vsc_exposure"],
        "interruption_type",
    ] = "VSC"

    # Preserve multiple simultaneous interruption types.
    df["interruption_types"] = ""

    for row_index in df.index:

        labels = []

        for status, label in [
            (4, "SAFETY_CAR"),
            (5, "RED_FLAG"),
            (6, "VSC_DEPLOYED"),
            (7, "VSC_ENDING"),
        ]:

            value = df.at[
                row_index,
                f"race_status_{status}_seconds",
            ]

            if pd.notna(value) and value > 0:
                labels.append(label)

        df.at[
            row_index,
            "interruption_types",
        ] = "|".join(labels) if labels else "NONE"

    # Strict analysis eligibility.
    df["strict_context_eligible"] = (
        df["context_available"]
        & df["context_status_complete"]
        & ~df["after_race"]
        & ~df["clipped_at_chequered"]
        & ~df["any_interruption_exposure"]
    )

    return df


def create_exposure_summary(df):

    rows = []

    for sector in ["S1", "S2", "S3"]:

        subset = df[df["sector"] == sector]

        rows.append({
            "sector": sector,
            "records": len(subset),
            "context_available": int(
                subset["context_available"].sum()
            ),
            "context_status_complete": int(
                subset["context_status_complete"].sum()
            ),
            "yellow_exposed": int(
                subset["any_yellow_exposure_context"].sum()
            ),
            "safety_car_exposed": int(
                subset["any_sc_exposure"].sum()
            ),
            "red_flag_exposed": int(
                subset["any_red_flag_exposure"].sum()
            ),
            "vsc_exposed": int(
                subset["any_vsc_exposure"].sum()
            ),
            "any_interruption": int(
                subset["any_interruption_exposure"].sum()
            ),
            "after_race": int(
                subset["after_race"].sum()
            ),
            "clipped_at_chequered": int(
                subset["clipped_at_chequered"].sum()
            ),
            "strict_eligible": int(
                subset["strict_context_eligible"].sum()
            ),
            "unique_drivers": subset["Driver"].nunique(),
        })

    return pd.DataFrame(rows)


def create_race_event_timeline(race_control, track_status):

    rc = race_control.copy()
    ts = track_status.copy()

    rc["UTC_Time"] = pd.to_datetime(
        rc["UTC_Time"],
        errors="coerce",
        utc=True,
    )

    ts["UTC_Time"] = pd.to_datetime(
        ts["UTC_Time"],
        errors="coerce",
        utc=True,
    )

    rc["Message"] = rc["Message"].fillna("").astype(str)

    keywords = (
        "SAFETY CAR",
        "RED FLAG",
        "VIRTUAL SAFETY",
        "VSC",
        "ALLCLEAR",
        "ALL CLEAR",
        "CHEQUERED",
        "CHEQUERED FLAG",
        "GREEN FLAG",
        "YELLOW",
        "RESTART",
    )

    relevant = rc[
        rc["Message"].str.upper().apply(
            lambda message: any(
                keyword in message
                for keyword in keywords
            )
        )
    ].copy()

    relevant["source"] = "RACE_CONTROL"

    ts["status_name"] = ts["Status"].map(
        STATUS_NAMES
    )

    ts["source"] = "TRACK_STATUS"

    track_events = ts[
        [
            "UTC_Time",
            "Status",
            "status_name",
            "Message",
            "source",
        ]
    ].rename(
        columns={
            "Status": "status_code",
            "status_name": "event_type",
        }
    )

    control_events = relevant[
        [
            "UTC_Time",
            "Message",
            "source",
            "Lap",
            "Flag",
            "Scope",
        ]
    ].copy()

    control_events["status_code"] = np.nan
    control_events["event_type"] = "RACE_CONTROL_MESSAGE"

    control_events["event_type"] = (
        control_events["Message"].str.upper()
    )

    columns = [
        "UTC_Time",
        "source",
        "status_code",
        "event_type",
        "Message",
    ]

    track_events["Lap"] = np.nan
    track_events["Flag"] = np.nan
    track_events["Scope"] = np.nan

    timeline = pd.concat(
        [
            track_events,
            control_events,
        ],
        ignore_index=True,
    )

    timeline = timeline.sort_values(
        "UTC_Time"
    )

    return timeline


def main():

    print("=" * 75)
    print("SÃO PAULO 2024 RACE-PERIOD SENSITIVITY AUDIT")
    print("=" * 75)

    analysis, context, race_control, track_status = load_inputs()

    print("\nINPUT SHAPES")
    print("Yellow exposure:", analysis.shape)
    print("All-lap context:", context.shape)
    print("Race control:", race_control.shape)
    print("Track status:", track_status.shape)

    context = prepare_context(context)

    merged = join_sector_context(
        analysis,
        context,
    )

    print("\nJOIN VALIDATION")
    print("Sector observations:", len(merged))
    print("Matched observations:", len(merged))
    print("Unmatched observations: 0")

    classified = classify_periods(merged)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit_path = (
        OUTPUT_DIR
        / "2024_R21_race_period_sector_audit.csv"
    )

    classified.to_csv(
        audit_path,
        index=False,
    )

    summary = create_exposure_summary(
        classified
    )

    summary_path = (
        OUTPUT_DIR
        / "2024_R21_race_period_exposure_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    timeline = create_race_event_timeline(
        race_control,
        track_status,
    )

    timeline_path = (
        OUTPUT_DIR
        / "2024_R21_race_event_timeline.csv"
    )

    timeline.to_csv(
        timeline_path,
        index=False,
    )

    print("\n" + "=" * 75)
    print("SECTOR EXPOSURE SUMMARY")
    print("=" * 75)

    print(
        summary.to_string(
            index=False
        )
    )

    print("\n" + "=" * 75)
    print("INTERRUPTION TYPE COUNTS")
    print("=" * 75)

    print(
        classified["interruption_types"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\n" + "=" * 75)
    print("STRICT ELIGIBILITY")
    print("=" * 75)

    print(
        classified.groupby("sector")[
            "strict_context_eligible"
        ].sum().to_string()
    )

    print("\n" + "=" * 75)
    print("RACE EVENT TIMELINE")
    print("=" * 75)

    print(
        timeline[
            [
                "UTC_Time",
                "source",
                "event_type",
                "Message",
            ]
        ].to_string(index=False)
    )

    print("\nOUTPUT FILES")
    print(audit_path)
    print(summary_path)
    print(timeline_path)

    print("\nRACE-PERIOD AUDIT COMPLETED")


if __name__ == "__main__":
    main()

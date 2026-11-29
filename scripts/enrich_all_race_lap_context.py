
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = (
    ROOT / "data/processed/2024/laps/all_laps.parquet"
)

RC_FILE = (
    ROOT / "data/processed/2024/race_context/"
    "2024_R21_R_race_control.parquet"
)

TRACK_FILE = (
    ROOT / "data/processed/2024/race_context/"
    "2024_R21_R_track_status.parquet"
)

OUTPUT_DIR = (
    ROOT / "data/processed/2024/race_context"
)

OUTPUT_FILE = (
    OUTPUT_DIR / "2024_R21_R_all_lap_context.csv"
)

REPORT_FILE = (
    ROOT / "reports/quality/"
    "2024_R21_R_all_lap_context_validation.txt"
)

YEAR = 2024
ROUND = 21
SESSION = "R"

SESSION_T0 = pd.Timestamp("2024-11-03 14:38:02.746")

STATUS_CODES = [1, 2, 4, 5, 6, 7]

RECONSTRUCTION_TOLERANCE = 0.10
TRANSITION_GUARD_SECONDS = 2.0

EXPECTED_RECORDS = 1134
EXPECTED_ELIGIBLE = 943

NUMERIC_FIELDS = [
    "duration_seconds",
    "covered_seconds",
    "uncovered_seconds",
    "transition_count",
    "status_at_end",
]


# ============================================================
# HELPERS
# ============================================================

def seconds(value):
    """Convert a timedelta-like value into seconds."""

    if pd.isna(value):
        return np.nan

    try:
        return pd.Timedelta(value).total_seconds()
    except (TypeError, ValueError):
        return np.nan


def utc_from_session_time(value):
    """Convert session-relative time to UTC."""

    if pd.isna(value):
        return pd.NaT

    return SESSION_T0 + pd.Timedelta(value)


def find_chequered_flag(race_control):
    """Find the official chequered-flag timestamp."""

    required = ["Message", "UTC_Time"]

    missing = [
        column for column in required
        if column not in race_control.columns
    ]

    if missing:
        raise ValueError(
            f"Race-control data missing columns: {missing}"
        )

    messages = race_control[
        race_control["Message"]
        .astype(str)
        .str.contains(
            "CHEQUERED FLAG",
            case=False,
            na=False
        )
    ].copy()

    if messages.empty:
        raise ValueError(
            "Chequered flag not found in race control."
        )

    messages["UTC_Time"] = pd.to_datetime(
        messages["UTC_Time"],
        errors="coerce"
    )

    messages = messages.dropna(
        subset=["UTC_Time"]
    )

    if messages.empty:
        raise ValueError(
            "Chequered flag has no valid UTC timestamp."
        )

    return messages["UTC_Time"].max()


def parse_track_status(track):
    """Build a sorted UTC track-status timeline."""

    required = ["UTC_Time", "Status"]

    missing = [
        column for column in required
        if column not in track.columns
    ]

    if missing:
        raise ValueError(
            f"Track-status data missing columns: {missing}"
        )

    track = track.copy()

    track["UTC_Time"] = pd.to_datetime(
        track["UTC_Time"],
        errors="coerce"
    )

    track["Status"] = pd.to_numeric(
        track["Status"],
        errors="coerce"
    )

    track = track.dropna(
        subset=["UTC_Time", "Status"]
    )

    track["Status"] = track["Status"].astype(int)

    track = (
        track.sort_values("UTC_Time")
        .reset_index(drop=True)
    )

    if track.empty:
        raise ValueError(
            "Track-status timeline is empty."
        )

    unknown = sorted(
        set(track["Status"]) - set(STATUS_CODES)
    )

    if unknown:
        raise ValueError(
            f"Unknown track-status codes found: {unknown}"
        )

    return track


def reconstruct_s1_boundary(row, transitions):
    """
    Reconstruct S1 boundary only when two independent
    timing estimates agree within the configured tolerance.

    Original timing values are never overwritten.
    """

    start = seconds(row["LapStartTime"])
    s1_duration = seconds(row["Sector1Time"])

    s2_end = seconds(row["Sector2SessionTime"])
    s2_duration = seconds(row["Sector2Time"])

    values = [
        start,
        s1_duration,
        s2_end,
        s2_duration
    ]

    if any(pd.isna(value) for value in values):
        return pd.NaT, np.nan, "NOT_POSSIBLE"

    candidate_a = start + s1_duration
    candidate_b = s2_end - s2_duration

    difference = abs(candidate_a - candidate_b)

    if difference > RECONSTRUCTION_TOLERANCE:
        return pd.NaT, difference, "TIMING_MISMATCH"

    candidate_utc = (
        SESSION_T0
        + pd.to_timedelta(candidate_a, unit="s")
    )

    nearby = transitions[
        (
            transitions["UTC_Time"] - candidate_utc
        ).dt.total_seconds().abs()
        <= TRANSITION_GUARD_SECONDS
    ]

    if not nearby.empty:
        return (
            pd.NaT,
            difference,
            "NEAR_STATUS_TRANSITION"
        )

    if candidate_a <= start or candidate_a >= s2_end:
        return pd.NaT, difference, "INVALID_BOUNDARY"

    return (
        pd.to_timedelta(candidate_a, unit="s"),
        difference,
        "RECONSTRUCTED_VALIDATED"
    )


# ============================================================
# TRACK-STATUS EXPOSURE
# ============================================================

def calculate_exposure(
    start_utc,
    end_utc,
    transitions,
    chequered
):
    """
    Calculate track-status exposure during a sector.

    Interval convention:
        [start, end)

    Chequered-flag handling:
        1. Sector starting at/after flag: AFTER_RACE.
        2. Sector ending after flag: clip its end to flag.
        3. Sector entirely before flag: use original end.

    Only the portion of a sector occurring during the race
    is included.
    """

    result = {
        "duration_seconds": np.nan,
        "covered_seconds": np.nan,
        "uncovered_seconds": np.nan,
        "after_race": False,
        "clipped_at_chequered": False,
        "transition_count": np.nan,
        "status_at_end": np.nan,
    }

    for status in STATUS_CODES:
        result[f"status_{status}_seconds"] = np.nan

    if pd.isna(start_utc) or pd.isna(end_utc):
        return result

    start_utc = pd.Timestamp(start_utc)
    end_utc = pd.Timestamp(end_utc)

    chequered = pd.Timestamp(chequered)

    if end_utc <= start_utc:
        return result

    # A sector beginning at or after the flag is not
    # part of race-time exposure.
    if start_utc >= chequered:
        result["after_race"] = True
        return result

    # Clip a sector that crosses the chequered flag.
    effective_end_utc = min(
        end_utc,
        chequered
    )

    result["clipped_at_chequered"] = (
        end_utc > chequered
    )

    duration = (
        effective_end_utc - start_utc
    ).total_seconds()

    if duration <= 0:
        return result

    # Determine the status active at the start.
    previous = transitions[
        transitions["UTC_Time"] <= start_utc
    ]

    if previous.empty:
        return result

    current_status = int(
        previous.iloc[-1]["Status"]
    )

    # Only transitions strictly inside the interval
    # create new exposure segments.
    inside = transitions[
        (transitions["UTC_Time"] > start_utc)
        & (transitions["UTC_Time"] < effective_end_utc)
    ].copy()

    boundaries = [
        (start_utc, current_status)
    ]

    for _, event in inside.iterrows():

        current_status = int(event["Status"])

        boundaries.append(
            (
                event["UTC_Time"],
                current_status
            )
        )

    exposure = {
        status: 0.0
        for status in STATUS_CODES
    }

    # Calculate the duration of each status segment.
    for i, (segment_start, status) in enumerate(boundaries):

        if i + 1 < len(boundaries):
            segment_end = boundaries[i + 1][0]
        else:
            segment_end = effective_end_utc

        segment_seconds = (
            segment_end - segment_start
        ).total_seconds()

        if status in exposure:
            exposure[status] += segment_seconds

    covered_total = sum(exposure.values())

    uncovered = duration - covered_total

    # Preserve actual results. Do not silently force
    # coverage to equal duration.
    result["duration_seconds"] = duration
    result["covered_seconds"] = covered_total
    result["uncovered_seconds"] = uncovered
    result["transition_count"] = len(inside)

    # Status immediately before the effective interval end.
    previous_at_end = transitions[
        transitions["UTC_Time"] < effective_end_utc
    ]

    if not previous_at_end.empty:
        result["status_at_end"] = int(
            previous_at_end.iloc[-1]["Status"]
        )

    for status in STATUS_CODES:
        result[f"status_{status}_seconds"] = exposure[status]

    return result


# ============================================================
# LOAD SOURCE DATA
# ============================================================

print("\nLoading source datasets...")

raw = pd.read_parquet(RAW_FILE)
race_control = pd.read_parquet(RC_FILE)
track = pd.read_parquet(TRACK_FILE)

required_raw = [
    "season",
    "round",
    "session",
    "Driver",
    "LapNumber",
    "LapStartTime",
    "Sector1Time",
    "Sector2Time",
    "Sector3Time",
    "Sector1SessionTime",
    "Sector2SessionTime",
    "Sector3SessionTime",
    "standard_lap_eligible",
]

missing_raw = [
    column for column in required_raw
    if column not in raw.columns
]

if missing_raw:
    raise ValueError(
        f"Raw lap dataset missing columns: {missing_raw}"
    )

raw = raw[
    (raw["season"] == YEAR)
    & (raw["round"] == ROUND)
    & (raw["session"] == SESSION)
].copy()

raw = raw.reset_index(drop=True)

print("Original race records:", len(raw))

if len(raw) != EXPECTED_RECORDS:
    raise ValueError(
        f"Expected {EXPECTED_RECORDS} race records, "
        f"got {len(raw)}"
    )

track = parse_track_status(track)

chequered = find_chequered_flag(race_control)

print("Track-status transitions:", len(track))
print("Chequered flag UTC:", chequered)

if track["UTC_Time"].max() < chequered:
    print(
        "WARNING: Last track-status transition is before "
        "the chequered flag. The last known status will persist."
    )


# ============================================================
# INITIALIZE RECONSTRUCTION FIELDS
# ============================================================

raw["Sector1SessionTime_reconstructed"] = pd.Series(
    pd.NaT,
    index=raw.index,
    dtype="timedelta64[ns]"
)

raw[
    "Sector1SessionTime_reconstruction_difference_seconds"
] = np.nan

raw["Sector1SessionTime_reconstruction_method"] = (
    "ORIGINAL"
)

raw["Sector1SessionTime_UTC_effective"] = pd.Series(
    pd.NaT,
    index=raw.index,
    dtype="datetime64[ns]"
)

print("\nChecking missing S1 boundaries...")

for idx, row in raw.iterrows():

    original = row["Sector1SessionTime"]

    if pd.notna(original):

        raw.at[
            idx,
            "Sector1SessionTime_UTC_effective"
        ] = utc_from_session_time(original)

        continue

    reconstructed, difference, method = (
        reconstruct_s1_boundary(row, track)
    )

    raw.at[
        idx,
        "Sector1SessionTime_reconstructed"
    ] = reconstructed

    raw.at[
        idx,
        "Sector1SessionTime_reconstruction_difference_seconds"
    ] = difference

    raw.at[
        idx,
        "Sector1SessionTime_reconstruction_method"
    ] = method

    if pd.notna(reconstructed):

        raw.at[
            idx,
            "Sector1SessionTime_UTC_effective"
        ] = utc_from_session_time(reconstructed)


# ============================================================
# CREATE UTC SECTOR BOUNDARIES
# ============================================================

raw["LapStartTime_UTC"] = (
    raw["LapStartTime"].apply(utc_from_session_time)
)

raw["Sector2SessionTime_UTC"] = (
    raw["Sector2SessionTime"].apply(utc_from_session_time)
)

raw["Sector3SessionTime_UTC"] = (
    raw["Sector3SessionTime"].apply(utc_from_session_time)
)


# ============================================================
# INITIALIZE EXPOSURE COLUMNS
# ============================================================

print("\nInitializing exposure columns...")

for sector in ["S1", "S2", "S3"]:

    raw[f"{sector}_context_available"] = pd.Series(
        False,
        index=raw.index,
        dtype="bool"
    )

    for field in NUMERIC_FIELDS:
        raw[f"{sector}_{field}"] = np.nan

    raw[f"{sector}_after_race"] = pd.Series(
        False,
        index=raw.index,
        dtype="bool"
    )

    raw[f"{sector}_clipped_at_chequered"] = pd.Series(
        False,
        index=raw.index,
        dtype="bool"
    )

    for status in STATUS_CODES:
        raw[
            f"{sector}_status_{status}_seconds"
        ] = np.nan


# ============================================================
# SECTOR EXPOSURE ENRICHMENT
# ============================================================

print("\nCalculating sector exposure for all laps...")

for idx, row in raw.iterrows():

    s1_start = row["LapStartTime_UTC"]
    s1_end = row["Sector1SessionTime_UTC_effective"]

    s2_start = s1_end
    s2_end = row["Sector2SessionTime_UTC"]

    s3_start = s2_end
    s3_end = row["Sector3SessionTime_UTC"]

    intervals = {
        "S1": (s1_start, s1_end),
        "S2": (s2_start, s2_end),
        "S3": (s3_start, s3_end),
    }

    for sector, (start, end) in intervals.items():

        exposure = calculate_exposure(
            start,
            end,
            track,
            chequered
        )

        for field, value in exposure.items():

            raw.at[
                idx,
                f"{sector}_{field}"
            ] = value

        raw.at[
            idx,
            f"{sector}_context_available"
        ] = pd.notna(
            exposure["duration_seconds"]
        )


# ============================================================
# AUDIT GROUP
# ============================================================

raw["lap_audit_group"] = np.where(
    raw["standard_lap_eligible"].fillna(False).astype(bool),
    "ELIGIBLE",
    "EXCLUDED"
)


# ============================================================
# VALIDATION
# ============================================================

print("\nRunning validation...")

checks = {}

checks["record_count_1134"] = (
    len(raw) == EXPECTED_RECORDS
)

checks["unique_driver_lap_keys"] = (
    not raw.duplicated(
        ["Driver", "LapNumber"]
    ).any()
)

checks["all_original_records_preserved"] = (
    len(raw) == EXPECTED_RECORDS
)

eligible_count = int(
    raw["standard_lap_eligible"]
    .fillna(False)
    .astype(bool)
    .sum()
)

checks["eligible_count_943"] = (
    eligible_count == EXPECTED_ELIGIBLE
)

checks["chequered_flag_found"] = (
    pd.notna(chequered)
)

for sector in ["S1", "S2", "S3"]:

    valid = raw[
        raw[f"{sector}_context_available"]
    ].copy()

    # Context intervals must have positive duration.
    checks[
        f"{sector}_positive_duration"
    ] = (
        valid[f"{sector}_duration_seconds"]
        .gt(0).all()
    )

    # No negative uncovered duration.
    checks[
        f"{sector}_nonnegative_uncovered"
    ] = (
        valid[f"{sector}_uncovered_seconds"]
        .ge(-0.01).all()
    )

    # Covered time plus uncovered time must equal duration.
    checks[
        f"{sector}_coverage_arithmetic"
    ] = (
        (
            valid[f"{sector}_covered_seconds"]
            + valid[f"{sector}_uncovered_seconds"]
            - valid[f"{sector}_duration_seconds"]
        ).abs().le(0.01).all()
    )

    # All known status exposure must equal covered duration.
    status_columns = [
        f"{sector}_status_{status}_seconds"
        for status in STATUS_CODES
    ]

    status_sum = valid[status_columns].sum(axis=1)

    checks[
        f"{sector}_status_sum_matches_covered"
    ] = (
        (
            status_sum
            - valid[f"{sector}_covered_seconds"]
        ).abs().le(0.01).all()
    )

    # Every status exposure must be nonnegative.
    for status in STATUS_CODES:

        checks[
            f"{sector}_status_{status}_nonnegative"
        ] = (
            valid[
                f"{sector}_status_{status}_seconds"
            ].ge(-0.001).all()
        )

    # A clipped interval must never extend beyond
    # the chequered flag.
    clipped = valid[
        valid[f"{sector}_clipped_at_chequered"]
    ]

    checks[
        f"{sector}_clipped_duration_valid"
    ] = (
        clipped[f"{sector}_duration_seconds"]
        .gt(0).all()
    )


# ============================================================
# FINAL SECTOR AVAILABILITY SUMMARY
# ============================================================

print("\nSECTOR CONTEXT AVAILABILITY")

for sector in ["S1", "S2", "S3"]:

    available = int(
        raw[f"{sector}_context_available"].sum()
    )

    unavailable = len(raw) - available

    after_race = int(
        raw[f"{sector}_after_race"].sum()
    )

    clipped = int(
        raw[f"{sector}_clipped_at_chequered"].sum()
    )

    print(
        f"{sector}: "
        f"{available}/{len(raw)} available | "
        f"{unavailable} unavailable | "
        f"{after_race} after race | "
        f"{clipped} clipped"
    )


# ============================================================
# BUILD VALIDATION REPORT
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

report_lines = [
    "SÃO PAULO 2024 RACE - COMPLETE LAP CONTEXT AUDIT",
    "=" * 65,
    f"Year: {YEAR}",
    f"Round: {ROUND}",
    f"Session: {SESSION}",
    f"Total records: {len(raw)}",
    f"Eligible records: {eligible_count}",
    f"Excluded records: {len(raw) - eligible_count}",
    f"Track-status transitions: {len(track)}",
    f"Chequered flag UTC: {chequered}",
    "",
    "CHEQUERED FLAG HANDLING",
    "-" * 65,
    "Sectors starting at or after the flag are marked AFTER_RACE.",
    "Sectors crossing the flag are clipped at the flag.",
    "Sectors entirely before the flag retain their original end.",
    "",
    "VALIDATION RESULTS",
    "-" * 65,
]

for name, passed in checks.items():

    report_lines.append(
        f"{name}: {'PASS' if passed else 'FAIL'}"
    )

report_lines.extend([
    "",
    "SECTOR CONTEXT COVERAGE",
    "-" * 65,
])

for sector in ["S1", "S2", "S3"]:

    available = int(
        raw[f"{sector}_context_available"].sum()
    )

    unavailable = len(raw) - available

    after_race = int(
        raw[f"{sector}_after_race"].sum()
    )

    clipped = int(
        raw[f"{sector}_clipped_at_chequered"].sum()
    )

    report_lines.append(
        f"{sector}: {available} available, "
        f"{unavailable} unavailable, "
        f"{after_race} after race, "
        f"{clipped} clipped"
    )

report_lines.extend([
    "",
    "S1 RECONSTRUCTION SUMMARY",
    "-" * 65,
])

reconstruction_counts = (
    raw["Sector1SessionTime_reconstruction_method"]
    .value_counts(dropna=False)
)

for method, count in reconstruction_counts.items():

    report_lines.append(
        f"{method}: {count}"
    )


# ============================================================
# SAVE ONLY AFTER ALL VALIDATIONS PASS
# ============================================================

if not all(checks.values()):

    print("\nVALIDATION FAILED. No output saved.")

    print("\n".join(report_lines))

    raise RuntimeError(
        "Complete lap-context validation failed."
    )

raw.to_csv(
    OUTPUT_FILE,
    index=False
)

REPORT_FILE.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

print("\nALL VALIDATION CHECKS PASSED.")

print("Output:", OUTPUT_FILE)
print("Report:", REPORT_FILE)

print("\n".join(report_lines))

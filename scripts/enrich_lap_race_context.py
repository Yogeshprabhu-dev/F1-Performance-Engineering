
from pathlib import Path
import pandas as pd


# ============================================================
# 1. PROJECT PATHS AND SESSION CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURES_FILE = (
    ROOT / "data/processed/2024/features/"
    "lap_performance_features.csv"
)

TRACK_STATUS_FILE = (
    ROOT / "data/processed/2024/race_context/"
    "2024_R21_R_track_status.csv"
)

RACE_CONTROL_FILE = (
    ROOT / "data/processed/2024/race_context/"
    "2024_R21_R_race_control.csv"
)

OUTPUT_FILE = (
    ROOT / "data/processed/2024/race_context/"
    "2024_R21_R_lap_context_v2.csv"
)

SESSION_T0 = pd.Timestamp("2024-11-03 14:38:02.746")

MAX_RECONSTRUCTION_DIFFERENCE_SECONDS = 0.10
TRANSITION_CHECK_WINDOW_SECONDS = 2.0
COVERAGE_TOLERANCE_SECONDS = 0.01


# ============================================================
# 2. LOAD AND FILTER SOURCE DATA
# ============================================================

def load_source_data():

    print("Loading São Paulo 2024 Race data...")

    features = pd.read_csv(
        FEATURES_FILE,
        low_memory=False
    )

    features = features[
        (features["season"] == 2024)
        & (features["round"] == 21)
        & (features["session"] == "R")
    ].copy().reset_index(drop=True)

    if features.empty:
        raise ValueError(
            "No São Paulo 2024 Race feature records found."
        )

    track = pd.read_csv(TRACK_STATUS_FILE)

    race_control = pd.read_csv(
        RACE_CONTROL_FILE,
        low_memory=False
    )

    required_feature_columns = [
        "Driver",
        "LapNumber",
        "LapStartTime",
        "Sector1Time",
        "Sector1SessionTime",
        "Sector2Time",
        "Sector2SessionTime",
        "Sector3SessionTime",
        "Sector3SessionTime",
    ]

    missing_columns = [
        column
        for column in required_feature_columns
        if column not in features.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns: {missing_columns}"
        )

    return features, track, race_control


# ============================================================
# 3. IDENTIFY CHEQUERED FLAG
# ============================================================

def get_checkered_time(race_control):

    race_control["UTC_Time"] = pd.to_datetime(
        race_control["UTC_Time"],
        errors="coerce"
    )

    checkered_rows = race_control[
        race_control["Message"].astype(str).str.contains(
            "CHEQUERED FLAG",
            case=False,
            na=False
        )
    ]

    if len(checkered_rows) != 1:
        raise ValueError(
            "Expected exactly one chequered flag message. "
            f"Found: {len(checkered_rows)}"
        )

    checkered_time = checkered_rows.iloc[0]["UTC_Time"]

    if pd.isna(checkered_time):
        raise ValueError(
            "Chequered flag timestamp is missing."
        )

    return checkered_time


# ============================================================
# 4. CONVERT SESSION TIMES TO UTC
# ============================================================

def convert_session_times(features):

    time_columns = [
        "LapStartTime",
        "Sector1SessionTime",
        "Sector2SessionTime",
        "Sector3SessionTime",
    ]

    for column in time_columns:

        features[column + "_UTC"] = (
            SESSION_T0
            + pd.to_timedelta(
                features[column],
                errors="coerce"
            )
        )

    return features


# ============================================================
# 5. RECONSTRUCT MISSING S1 BOUNDARIES
# ============================================================

def reconstruct_s1_boundaries(features):

    print("\n========== S1 RECONSTRUCTION ==========")

    # Preserve original timestamp.
    original_boundary = (
        features["Sector1SessionTime_UTC"].copy()
    )

    # Independent reconstruction candidates.
    s1_duration = pd.to_timedelta(
        features["Sector1Time"],
        errors="coerce"
    )

    s2_duration = pd.to_timedelta(
        features["Sector2Time"],
        errors="coerce"
    )

    candidate_from_lap = (
        features["LapStartTime_UTC"]
        + s1_duration
    )

    candidate_from_s2 = (
        features["Sector2SessionTime_UTC"]
        - s2_duration
    )

    missing_s1 = original_boundary.isna()

    reconstructable = (
        missing_s1
        & candidate_from_lap.notna()
        & candidate_from_s2.notna()
    )

    # Create separate reconstruction fields.
    features["Sector1SessionTime_reconstructed"] = pd.Series(
    pd.NaT,
    index=features.index,
    dtype="timedelta64[ns]"
    )

    features["Sector1SessionTime_UTC_reconstructed"] = pd.NaT

    features[
        "Sector1SessionTime_reconstruction_difference_seconds"
    ] = float("nan")

    features["Sector1SessionTime_reconstructed_flag"] = False

    features["Sector1SessionTime_reconstruction_method"] = (
        "ORIGINAL"
    )

    # Calculate the independent estimate difference.
    difference = (
        candidate_from_lap - candidate_from_s2
    ).dt.total_seconds()

    # Store reconstructed values without overwriting originals.
    features.loc[
        reconstructable,
        "Sector1SessionTime_reconstructed"
    ] = (
        candidate_from_lap[reconstructable]
        - SESSION_T0
    )

    features.loc[
        reconstructable,
        "Sector1SessionTime_UTC_reconstructed"
    ] = candidate_from_lap[reconstructable]

    features.loc[
        reconstructable,
        "Sector1SessionTime_reconstruction_difference_seconds"
    ] = difference[reconstructable]

    features.loc[
        reconstructable,
        "Sector1SessionTime_reconstructed_flag"
    ] = True

    features.loc[
        reconstructable,
        "Sector1SessionTime_reconstruction_method"
    ] = "LAPSTART_PLUS_SECTOR1TIME"

    # Effective boundary:
    # Original timestamp where available, otherwise reconstructed.
    features["Sector1SessionTime_UTC_effective"] = (
        original_boundary.copy()
    )

    features.loc[
        reconstructable,
        "Sector1SessionTime_UTC_effective"
    ] = candidate_from_lap[reconstructable]

    # Reject missing timestamps that cannot be reconstructed.
    if reconstructable.sum() != missing_s1.sum():

        raise ValueError(
            "Not every missing S1 timestamp has sufficient "
            "timing information for reconstruction."
        )

    print("Original missing S1 timestamps:", int(missing_s1.sum()))
    print("Reconstructed timestamps:", int(reconstructable.sum()))

    for index in features.index[reconstructable]:

        row = features.loc[index]

        print(
            f"{row['Driver']} Lap {row['LapNumber']}: "
            f"Difference = "
            f"{row['Sector1SessionTime_reconstruction_difference_seconds']:.3f} s"
        )

    return features, reconstructable


# ============================================================
# 6. PREPARE TRACK STATUS INTERVALS
# ============================================================

def prepare_track_status(track, checkered_time):

    track["UTC_Time"] = pd.to_datetime(
        track["UTC_Time"],
        errors="coerce"
    )

    track = (
        track.dropna(subset=["UTC_Time"])
        .sort_values("UTC_Time")
        .reset_index(drop=True)
    )

    if track.empty:
        raise ValueError(
            "Track-status dataset is empty."
        )

    if track["UTC_Time"].duplicated().any():

        raise ValueError(
            "Duplicate track-status timestamps detected."
        )

    if track.iloc[-1]["UTC_Time"] >= checkered_time:

        raise ValueError(
            "Final track-status transition is not before "
            "the chequered flag."
        )

    if track.iloc[-1]["Message"].lower() != "allclear":

        raise ValueError(
            "Final observed track status is not AllClear. "
            "Automatic final interval extension is not allowed."
        )

    track["Status"] = pd.to_numeric(
        track["Status"],
        errors="raise"
    ).astype(int)

    # Build transition intervals.
    track["EndUTC"] = track["UTC_Time"].shift(-1)

    # Final observed AllClear state ends at chequered flag.
    track.loc[
        track.index[-1],
        "EndUTC"
    ] = checkered_time

    if (
        track["EndUTC"] <= track["UTC_Time"]
    ).any():

        raise ValueError(
            "Invalid track-status interval detected."
        )

    return track


# ============================================================
# 7. VALIDATE RECONSTRUCTED BOUNDARIES
# ============================================================

def validate_reconstructed_boundaries(
    features,
    reconstructable,
    track,
    checkered_time
):

    print("\n========== RECONSTRUCTION VALIDATION ==========")

    reconstructed_rows = features[
        reconstructable
    ]

    for _, row in reconstructed_rows.iterrows():

        driver = row["Driver"]
        lap_number = row["LapNumber"]

        boundary = row[
            "Sector1SessionTime_UTC_reconstructed"
        ]

        difference = abs(
            row[
                "Sector1SessionTime_reconstruction_difference_seconds"
            ]
        )

        # Check independent timing estimates.
        if difference > MAX_RECONSTRUCTION_DIFFERENCE_SECONDS:

            raise ValueError(
                f"Reconstruction difference too large: "
                f"{driver} Lap {lap_number}: "
                f"{difference:.3f} seconds"
            )

        # Check that the boundary is after lap start.
        lap_start = row["LapStartTime_UTC"]

        if boundary <= lap_start:

            raise ValueError(
                f"Invalid reconstructed S1 boundary: "
                f"{driver} Lap {lap_number}"
            )

        # Check boundary is before S2 completion.
        s2_end = row["Sector2SessionTime_UTC"]

        if boundary >= s2_end:

            raise ValueError(
                f"Reconstructed S1 boundary occurs after "
                f"S2 completion: {driver} Lap {lap_number}"
            )

        if boundary >= checkered_time:

            raise ValueError(
                f"Reconstructed boundary occurs after race end: "
                f"{driver} Lap {lap_number}"
            )

        # Reject if any track-status transition occurs nearby.
        window = pd.Timedelta(
            seconds=TRANSITION_CHECK_WINDOW_SECONDS
        )

        nearby_transitions = track[
            (
                track["UTC_Time"] >= boundary - window
            )
            & (
                track["UTC_Time"] <= boundary + window
            )
        ]

        if not nearby_transitions.empty:

            raise ValueError(
                f"Track-status transition within "
                f"{TRANSITION_CHECK_WINDOW_SECONDS} seconds of "
                f"{driver} Lap {lap_number} reconstructed boundary."
            )

        print(
            f"{driver} Lap {lap_number}: PASS | "
            f"Difference {difference:.3f}s | "
            f"No nearby status transitions"
        )

    print(
        "\nAll reconstructed boundaries passed validation."
    )


# ============================================================
# 8. ENRICH SECTOR TRACK-STATUS EXPOSURE
# ============================================================

def enrich_sector_context(
    features,
    track,
    checkered_time
):

    print("\n========== SECTOR CONTEXT ENRICHMENT ==========")

    sectors = [
        (
            "S1",
            "LapStartTime_UTC",
            "Sector1SessionTime_UTC_effective"
        ),
        (
            "S2",
            "Sector1SessionTime_UTC_effective",
            "Sector2SessionTime_UTC"
        ),
        (
            "S3",
            "Sector2SessionTime_UTC",
            "Sector3SessionTime_UTC"
        ),
    ]

    status_codes = sorted(
        track["Status"].unique().tolist()
    )

    for sector_name, start_column, end_column in sectors:

        print(f"\nProcessing {sector_name}...")

        duration_values = []
        covered_values = []
        uncovered_values = []
        after_race_values = []
        clipped_values = []
        transition_counts = []
        status_at_end_values = []
        message_at_end_values = []

        exposure_values = {
            code: [] for code in status_codes
        }

        for _, lap in features.iterrows():

            start = lap[start_column]
            original_end = lap[end_column]

            # Missing timing information.
            if (
                pd.isna(start)
                or pd.isna(original_end)
                or original_end <= start
            ):

                duration_values.append(float("nan"))
                covered_values.append(float("nan"))
                uncovered_values.append(float("nan"))
                after_race_values.append(pd.NA)
                clipped_values.append(pd.NA)
                transition_counts.append(pd.NA)
                status_at_end_values.append(pd.NA)
                message_at_end_values.append(None)

                for code in status_codes:
                    exposure_values[code].append(float("nan"))

                continue

            # Sector entirely after race completion.
            if start >= checkered_time:

                duration_values.append(0.0)
                covered_values.append(0.0)
                uncovered_values.append(0.0)
                after_race_values.append(True)
                clipped_values.append(False)
                transition_counts.append(0)
                status_at_end_values.append(pd.NA)
                message_at_end_values.append(None)

                for code in status_codes:
                    exposure_values[code].append(0.0)

                continue

            # Clip sector at the chequered flag.
            effective_end = min(
                original_end,
                checkered_time
            )

            clipped = original_end > checkered_time

            duration = (
                effective_end - start
            ).total_seconds()

            exposure = {
                code: 0.0
                for code in status_codes
            }

            covered = 0.0

            # Count transitions during the sector.
            transitions = track[
                (track["UTC_Time"] > start)
                & (track["UTC_Time"] <= effective_end)
            ]

            # Calculate overlap with each status interval.
            for _, status in track.iterrows():

                status_start = status["UTC_Time"]
                status_end = status["EndUTC"]

                overlap_start = max(
                    start,
                    status_start
                )

                overlap_end = min(
                    effective_end,
                    status_end
                )

                seconds = max(
                    0.0,
                    (
                        overlap_end - overlap_start
                    ).total_seconds()
                )

                if seconds > 0:

                    code = int(status["Status"])

                    exposure[code] += seconds
                    covered += seconds

            uncovered = duration - covered

            # Determine status at effective sector completion.
            applicable = track[
                track["UTC_Time"] <= effective_end
            ]

            if applicable.empty:

                end_status = pd.NA
                end_message = None

            else:

                last_status = applicable.iloc[-1]

                end_status = int(last_status["Status"])
                end_message = str(last_status["Message"])

            duration_values.append(duration)
            covered_values.append(covered)
            uncovered_values.append(uncovered)
            after_race_values.append(False)
            clipped_values.append(clipped)
            transition_counts.append(len(transitions))
            status_at_end_values.append(end_status)
            message_at_end_values.append(end_message)

            for code in status_codes:

                exposure_values[code].append(
                    exposure[code]
                )

        prefix = sector_name + "_"

        features[prefix + "duration_seconds"] = duration_values

        features[prefix + "covered_seconds"] = covered_values

        features[prefix + "uncovered_seconds"] = uncovered_values

        features[prefix + "after_race"] = pd.array(
            after_race_values,
            dtype="boolean"
        )

        features[prefix + "clipped_at_chequered"] = pd.array(
            clipped_values,
            dtype="boolean"
        )

        features[prefix + "transition_count"] = transition_counts

        features[prefix + "status_at_end"] = status_at_end_values

        features[prefix + "message_at_end"] = message_at_end_values

        for code in status_codes:

            features[
                prefix + f"status_{code}_seconds"
            ] = exposure_values[code]

    return features, sectors, status_codes


# ============================================================
# 9. VALIDATE ENRICHED SECTOR EXPOSURE
# ============================================================

def validate_enrichment(features, sectors):

    print("\n========== ENRICHMENT VALIDATION ==========")

    validation_results = {}

    for sector_name, _, _ in sectors:

        prefix = sector_name + "_"

        uncovered = features[
            prefix + "uncovered_seconds"
        ]

        after_race = features[
            prefix + "after_race"
        ]

        valid = (
            uncovered.notna()
            & (~after_race.fillna(False))
        )

        if valid.sum() == 0:

            raise ValueError(
                f"No valid intervals found for {sector_name}."
            )

        maximum_uncovered = uncovered[valid].abs().max()

        passed = (
            maximum_uncovered
            < COVERAGE_TOLERANCE_SECONDS
        )

        validation_results[sector_name] = {
            "counted_intervals": int(valid.sum()),
            "maximum_uncovered_seconds": float(
                maximum_uncovered
            ),
            "validation_passed": bool(passed),
        }

        print(
            f"{sector_name}: "
            f"{int(valid.sum())} counted intervals | "
            f"Maximum uncovered: {maximum_uncovered:.6f}s | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    if not all(
        result["validation_passed"]
        for result in validation_results.values()
    ):

        raise RuntimeError(
            "Sector exposure validation failed. "
            "Output will not be saved."
        )

    return validation_results


# ============================================================
# 10. PRINT RECONSTRUCTION SUMMARY
# ============================================================

def print_reconstruction_summary(features, status_codes):

    print("\n========== RECONSTRUCTION SUMMARY ==========")

    reconstructed = features[
        features["Sector1SessionTime_reconstructed_flag"]
    ]

    print(
        "Reconstructed S1 boundaries:",
        len(reconstructed)
    )

    if not reconstructed.empty:

        columns = [
            "Driver",
            "LapNumber",
            "Sector1SessionTime",
            "Sector1SessionTime_reconstructed",
            "Sector1SessionTime_reconstruction_difference_seconds",
            "Sector1SessionTime_reconstruction_method",
        ]

        print(
            reconstructed[columns].to_string(index=False)
        )

    print("\n========== STATUS EXPOSURE TOTALS ==========")

    for sector in ["S1", "S2", "S3"]:

        print(f"\n{sector}")

        for code in status_codes:

            column = (
                sector
                + f"_status_{code}_seconds"
            )

            total = features[column].sum()

            print(
                f"Status {code}: {total:.3f} seconds"
            )


# ============================================================
# 11. MAIN PIPELINE
# ============================================================

def main():

    features, track, race_control = load_source_data()

    checkered_time = get_checkered_time(
        race_control
    )

    print("Race-end boundary:", checkered_time)

    features = convert_session_times(
        features
    )

    features, reconstructable = reconstruct_s1_boundaries(
        features
    )

    track = prepare_track_status(
        track,
        checkered_time
    )

    validate_reconstructed_boundaries(
        features,
        reconstructable,
        track,
        checkered_time
    )

    features, sectors, status_codes = enrich_sector_context(
        features,
        track,
        checkered_time
    )

    validation_results = validate_enrichment(
        features,
        sectors
    )

    print_reconstruction_summary(
        features,
        status_codes
    )

    # Save only after all validation checks pass.
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    features.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n========== FINAL ENRICHMENT SUMMARY ==========")

    print("Event: São Paulo Grand Prix")
    print("Season: 2024")
    print("Session: Race")
    print("Lap records:", len(features))
    print("Track-status codes:", status_codes)
    print("Chequered flag:", checkered_time)

    print(
        "Reconstructed boundaries:",
        len(reconstructable[reconstructable])
    )

    print("Sector validation:")

    for sector, result in validation_results.items():

        print(
            sector,
            ":",
            "PASS" if result["validation_passed"] else "FAIL"
        )

    print("\nOverall validation: PASS")

    print(
        "Output:",
        OUTPUT_FILE.relative_to(ROOT)
    )

    print("V1 dataset modified: NO")
    print("Original feature dataset modified: NO")
    print("\nV2 enrichment completed successfully.")


if __name__ == "__main__":
    main()

"""Data validation and quality report tests."""

import pandas as pd
from src.validation.schema_validation import validate_laps_dataframe
from src.validation.quality_report import summarize_manifest
from src.data_processing.cleaning import flag_lap_records


def test_validate_laps_empty_and_missing_cols():
    res_empty = validate_laps_dataframe(pd.DataFrame())
    assert not res_empty.passed
    assert res_empty.row_count == 0

    res_missing = validate_laps_dataframe(pd.DataFrame({"Driver": ["VER"]}))
    assert not res_missing.passed
    assert "LapNumber" in res_missing.missing_columns


def test_validate_laps_and_flagging():
    df = pd.DataFrame({
        "Driver": ["VER", "LEC", "HAM"],
        "LapNumber": [1, 1, 1],
        "LapTime": [91.2, 91.5, None],
        "PitInTime": [None, None, "2024-03-02T15:10:00Z"],
    })
    res = validate_laps_dataframe(df)
    assert res.passed
    assert res.row_count == 3

    flagged = flag_lap_records(df)
    assert len(flagged) == 3  # no silent drops
    assert list(flagged["is_valid_lap_time"]) == [True, True, False]
    assert list(flagged["is_pit_lap"]) == [False, False, True]


def test_manifest_baseline_counts():
    summary = summarize_manifest()
    assert summary["total_sessions"] == 240
    assert summary["total_lap_records"] == 129693
    assert summary["by_season"][2024] == {"sessions": 120, "lap_records": 64041}
    assert summary["by_season"][2025] == {"sessions": 120, "lap_records": 65652}

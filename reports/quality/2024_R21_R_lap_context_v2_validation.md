# São Paulo 2024 Race Context V2 Validation

**Overall validation: PASS**

## Dataset comparison

- V1 records: 943
- V2 records: 943
- V1 columns: 125
- V2 columns: 131
- V1-only columns: 0
- V2-only columns: 6
- V1 duplicate keys: 0
- V2 duplicate keys: 0

## Reconstructed boundaries

| Driver | Lap | Signed difference (seconds) | Method |
|---|---:|---:|---|
| LAW | 62 | -0.050 | LAPSTART_PLUS_SECTOR1TIME |
| PER | 54 | -0.030 | LAPSTART_PLUS_SECTOR1TIME |

## Sector coverage

| Sector | Counted intervals | Max uncovered (seconds) | Result |
|---|---:|---:|---|
| S1 | 943 | 0.000000 | PASS |
| S2 | 943 | 0.000000 | PASS |
| S3 | 943 | 0.000000 | PASS |

## Changed original columns

- `S1_after_race`: 2 rows
- `S1_clipped_at_chequered`: 2 rows
- `S1_covered_seconds`: 2 rows
- `S1_duration_seconds`: 2 rows
- `S1_message_at_end`: 2 rows
- `S1_status_1_seconds`: 2 rows
- `S1_status_2_seconds`: 2 rows
- `S1_status_4_seconds`: 2 rows
- `S1_status_5_seconds`: 2 rows
- `S1_status_6_seconds`: 2 rows
- `S1_status_7_seconds`: 2 rows
- `S1_status_at_end`: 2 rows
- `S1_transition_count`: 2 rows
- `S1_uncovered_seconds`: 2 rows
- `S2_after_race`: 2 rows
- `S2_clipped_at_chequered`: 2 rows
- `S2_covered_seconds`: 2 rows
- `S2_duration_seconds`: 2 rows
- `S2_message_at_end`: 2 rows
- `S2_status_1_seconds`: 2 rows
- `S2_status_2_seconds`: 2 rows
- `S2_status_4_seconds`: 2 rows
- `S2_status_5_seconds`: 2 rows
- `S2_status_6_seconds`: 2 rows
- `S2_status_7_seconds`: 2 rows
- `S2_status_at_end`: 2 rows
- `S2_transition_count`: 2 rows
- `S2_uncovered_seconds`: 2 rows

## New V2 columns

- `Sector1SessionTime_UTC_effective`
- `Sector1SessionTime_UTC_reconstructed`
- `Sector1SessionTime_reconstructed`
- `Sector1SessionTime_reconstructed_flag`
- `Sector1SessionTime_reconstruction_difference_seconds`
- `Sector1SessionTime_reconstruction_method`

## Validation checks

- [x] same_row_count: PASS
- [x] v1_unique_keys: PASS
- [x] v2_unique_keys: PASS
- [x] same_lap_keys: PASS
- [x] all_v1_columns_preserved: PASS
- [x] expected_new_columns: PASS
- [x] only_expected_sector_context_columns_changed: PASS
- [x] only_two_expected_laps_changed: PASS
- [x] exactly_two_reconstructed_boundaries: PASS
- [x] reconstruction_difference_within_0_10_seconds: PASS
- [x] all_sector_coverage_checks_pass: PASS

## Qualification

Reconstructed S1 timestamps are estimates, not original FastF1 timing values. Validation applies to this São Paulo 2024 Race dataset and does not establish season-wide validity.

V1 and the original feature dataset were not modified.

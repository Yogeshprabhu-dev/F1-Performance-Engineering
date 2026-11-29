# Strategy Model Comparison (Rolling Chronological, 12 Races)

Source: `reports/strategy_validation/model_v2_comparison.csv`

| Candidate | MAE (s) | RMSE (s) | Bias (s) | Median AE (s) | Coverage (%) | Avg Width (s) |
|---|---:|---:|---:|---:|---:|---:|
| `pace_only` | 106.792 | 141.546 | -5.164 | 64.246 | 68.3 | 321.2 |
| `pace_plus_pit` | 106.789 | 141.526 | +4.558 | 68.670 | 65.0 | 324.0 |
| `pace_plus_tyre` | 106.792 | 141.546 | -5.164 | 64.246 | 68.3 | 321.2 |
| `pace_plus_pit_and_tyre` | 106.789 | 141.526 | +4.558 | 68.670 | 65.0 | 324.0 |

**Decision**: `pace_only` is retained as the recommended model because additional components did not meaningfully improve out-of-sample MAE or Median AE.

# Strategy Uncertainty Validation

- **V1 Monte Carlo (90% nominal)**: `3.3%` actual coverage (`35.1s` avg width).
- **V2 Empirical Residual Intervals (`compute_empirical_interval`)**: `68.3%` actual coverage (`321.2s` avg width) on `pace_only` across 12 rolling chronological races.
- **Status**: Labeled **Experimental** because small rolling sample sizes (<20 race-level residual batches) yield coverage below nominal 90%.

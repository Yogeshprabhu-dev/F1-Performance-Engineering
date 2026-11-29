# Strategy Model Limitations

1. **No Fuel-Mass Telemetry**: Fuel burn cannot be separated from tyre wear in observational lap times (`fuel_corrected = False`).
2. **SC/VSC Multipliers**: `0.55` (SC) and `0.70` (VSC) remain user-configurable assumptions because neutralizing-lap comparisons require paired on-track vs pit-lane cars on the exact same laps.
3. **WET Compound Sparsity**: Only 2 qualifying green-flag WET stints met the ≥5-lap threshold across 48 races.
4. **Future Race Events**: Chronological prediction at lap 15 cannot anticipate future Safety Cars, weather shifts, or mechanical retirements.

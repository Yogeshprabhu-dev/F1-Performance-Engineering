"""Tests for Track Map & Telemetry fixes using actual Bahrain 2024 Qualifying data."""

import pandas as pd
from src.engineering.telemetry_pipeline import (
    ensure_distance_column,
    align_telemetry_by_distance,
    prepare_position_track,
)


def test_bahrain_car_telemetry_distance_and_alignment():
    car = pd.read_csv("data/raw/2024/01_bahrain_grand_prix/qualifying/telemetry_all_drivers/car/VER_car_data.csv")
    with_dist = ensure_distance_column(car)
    assert "Distance" in with_dist.columns
    assert with_dist["Distance"].max() > 4000.0  # Bahrain ~5.4 km

    aligned = align_telemetry_by_distance(car)
    assert not aligned.empty
    for ch in ("Speed", "Throttle", "Brake", "nGear", "RPM", "DRS"):
        assert ch in aligned.columns


def test_bahrain_position_track_continuity_and_speed_merge():
    pos = pd.read_csv("data/raw/2024/01_bahrain_grand_prix/qualifying/telemetry_all_drivers/position/VER_position_data.csv")
    car = pd.read_csv("data/raw/2024/01_bahrain_grand_prix/qualifying/telemetry_all_drivers/car/VER_car_data.csv")
    track = prepare_position_track(pos, car)
    assert len(track) > 300
    assert track["X"].notna().all()
    assert track["Y"].notna().all()
    assert "Speed" in track.columns
    assert track["Speed"].notna().any()

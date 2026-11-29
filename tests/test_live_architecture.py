"""Tests for live-data mode resolution and fallback."""

from src.data_collection.live.live_status import DataMode, resolve_data_mode


def test_live_fallback_never_claims_live():
    status = resolve_data_mode(live_stream_active=False, cache_available=True)
    assert status.mode == DataMode.LATEST_AVAILABLE
    assert status.is_live is False

    hist = resolve_data_mode(live_stream_active=True, requested_historical=True)
    assert hist.mode == DataMode.HISTORICAL
    assert hist.is_live is False

    live = resolve_data_mode(live_stream_active=True, requested_historical=False)
    assert live.mode == DataMode.LIVE
    assert live.is_live is True

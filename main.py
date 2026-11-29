"""Main entry point for F1 Performance Engineering."""

from src.validation.quality_report import summarize_manifest
from src.data_collection.live.live_status import resolve_data_mode


def main() -> None:
    summary = summarize_manifest()
    status = resolve_data_mode(live_stream_active=False, cache_available=True)
    print(f"F1 Performance Engineering | Mode: {status.mode.value}")
    print(f"Sessions: {summary['total_sessions']} | Lap records: {summary['total_lap_records']}")


if __name__ == "__main__":
    main()

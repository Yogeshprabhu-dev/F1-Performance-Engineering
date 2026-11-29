"""Historical FastF1 data collection with bounded retries and cache-first loading."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional
import fastf1
import pandas as pd

from src.data_collection.fastf1_config import configure_fastf1
from src.utils.logger import get_logger

logger = get_logger("historical_loader")


def retry_with_backoff(
    func: Callable[[], Any],
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 8.0,
) -> Any:
    """Execute func with bounded exponential backoff."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                break
            delay = min(base_delay * (2 ** attempt), max_delay)
            logger.warning("Attempt %d/%d failed (%s); retrying in %.1fs", attempt + 1, max_retries, exc, delay)
            time.sleep(delay)
    raise RuntimeError(f"Operation failed after {max_retries} attempts: {last_exc}") from last_exc


def get_event_schedule(season: int) -> pd.DataFrame:
    """Retrieve the FastF1 event schedule for a season."""
    configure_fastf1()
    return retry_with_backoff(lambda: fastf1.get_event_schedule(season))


def load_historical_session(
    season: int,
    event: str | int,
    session_code: str,
    load_telemetry: bool = True,
    load_weather: bool = True,
    load_messages: bool = True,
):
    """Load a historical FastF1 session using local cache and bounded retries."""
    configure_fastf1()

    def _load():
        session = fastf1.get_session(season, event, session_code)
        session.load(
            laps=True,
            telemetry=load_telemetry,
            weather=load_weather,
            messages=load_messages,
        )
        return session

    return retry_with_backoff(_load)

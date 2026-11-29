"""Streaming parser for raw SignalR live timing messages."""

from __future__ import annotations

import json
from typing import Optional
from src.data_collection.live.schemas import LiveTimingMessage
from src.utils.time_utils import utc_now_iso


def parse_raw_message(raw_line: str) -> Optional[LiveTimingMessage]:
    """Parse a raw JSON/SignalR line into a LiveTimingMessage, or None if invalid."""
    if not raw_line or not raw_line.strip():
        return None
    try:
        data = json.loads(raw_line)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    topic = data.get("topic") or data.get("M") or "Unknown"
    payload = data.get("payload") if isinstance(data.get("payload"), dict) else data.get("A", {})
    if not isinstance(payload, dict):
        payload = {"raw": payload}
    ts = str(data.get("timestamp_utc") or utc_now_iso())
    msg_id = data.get("message_id")
    return LiveTimingMessage(topic=str(topic), payload=payload, timestamp_utc=ts, message_id=msg_id)

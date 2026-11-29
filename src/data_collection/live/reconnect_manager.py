"""Bounded exponential-backoff reconnection manager."""

from __future__ import annotations


class ReconnectManager:
    """Tracks reconnection attempts with bounded exponential backoff."""

    def __init__(self, max_attempts: int = 5, base_delay_s: float = 1.0, max_delay_s: float = 30.0):
        self.max_attempts = max_attempts
        self.base_delay_s = base_delay_s
        self.max_delay_s = max_delay_s
        self.attempts = 0

    def can_retry(self) -> bool:
        return self.attempts < self.max_attempts

    def next_delay(self) -> float:
        delay = min(self.base_delay_s * (2 ** self.attempts), self.max_delay_s)
        self.attempts += 1
        return delay

    def reset(self) -> None:
        self.attempts = 0

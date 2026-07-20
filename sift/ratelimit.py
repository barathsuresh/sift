"""Process-wide rate limiter for NVIDIA NIM API calls.

NVIDIA's API tier used here caps requests at 40/min. embedder.py and
generator.py share a single limiter instance so embedding and chat
calls both count against the same budget.
"""

from __future__ import annotations

import threading
import time

NVIDIA_MAX_CALLS_PER_MINUTE = 40


class RateLimiter:
    """Sliding-window limiter: at most max_calls within any trailing
    period_seconds window. acquire() blocks the caller rather than
    rejecting, since sift's callers (embedder/generator) always want
    the request to eventually go through, just paced correctly."""

    def __init__(self, max_calls: int, period_seconds: float):
        self.max_calls = max_calls
        self.period_seconds = period_seconds
        self._lock = threading.Lock()
        self._call_times: list[float] = []

    def acquire(self) -> None:
        """Block, if needed, until a call is allowed under the rate cap."""
        with self._lock:
            now = time.monotonic()
            self._call_times = [
                t for t in self._call_times if now - t < self.period_seconds
            ]
            if len(self._call_times) >= self.max_calls:
                sleep_for = self.period_seconds - (now - self._call_times[0])
                if sleep_for > 0:
                    time.sleep(sleep_for)
                now = time.monotonic()
                self._call_times = [
                    t for t in self._call_times if now - t < self.period_seconds
                ]
            self._call_times.append(time.monotonic())


nvidia_rate_limiter = RateLimiter(
    max_calls=NVIDIA_MAX_CALLS_PER_MINUTE, period_seconds=60.0
)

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
        """Block, if needed, until a call is allowed under the rate cap.

        Safe under concurrency: the lock is only ever held to inspect and
        update the window, never across the sleep -- otherwise one sleeping
        caller would freeze every other thread waiting on the lock (which
        deadlocks a thread pool of embedding workers)."""
        while True:
            with self._lock:
                now = time.monotonic()
                self._call_times = [
                    t for t in self._call_times if now - t < self.period_seconds
                ]
                if len(self._call_times) < self.max_calls:
                    self._call_times.append(now)
                    return
                sleep_for = self.period_seconds - (now - self._call_times[0])
            # Lock released before sleeping; re-check the window on wake
            # since other threads may have consumed slots meanwhile.
            time.sleep(max(sleep_for, 0.0))


nvidia_rate_limiter = RateLimiter(
    max_calls=NVIDIA_MAX_CALLS_PER_MINUTE, period_seconds=60.0
)

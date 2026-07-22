"""Tests for sift.ratelimit's sliding-window RateLimiter.

Monkeypatches time.monotonic/time.sleep so the tests run instantly
instead of actually waiting out the rate window.
"""

from __future__ import annotations

import sift.ratelimit as ratelimit
from sift.ratelimit import RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleep_calls: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleep_calls.append(seconds)
        self.now += seconds


def _install_fake_clock(monkeypatch) -> FakeClock:
    clock = FakeClock()
    monkeypatch.setattr(ratelimit.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(ratelimit.time, "sleep", clock.sleep)
    return clock


def test_allows_calls_under_the_cap_without_sleeping(monkeypatch):
    clock = _install_fake_clock(monkeypatch)
    limiter = RateLimiter(max_calls=3, period_seconds=60.0)

    limiter.acquire()
    limiter.acquire()
    limiter.acquire()

    assert clock.sleep_calls == []


def test_blocks_once_cap_is_hit_within_the_window(monkeypatch):
    clock = _install_fake_clock(monkeypatch)
    limiter = RateLimiter(max_calls=2, period_seconds=60.0)

    limiter.acquire()  # t=0
    limiter.acquire()  # t=0
    limiter.acquire()  # 3rd call must wait for the 1st to fall out of the window

    assert clock.sleep_calls == [60.0]
    assert clock.now == 60.0


def test_old_calls_outside_window_dont_count(monkeypatch):
    clock = _install_fake_clock(monkeypatch)
    limiter = RateLimiter(max_calls=2, period_seconds=60.0)

    limiter.acquire()  # t=0
    clock.now = 61.0  # first call has aged out of the 60s window
    limiter.acquire()  # should not block: only 1 call (the first) is even in history,
    limiter.acquire()  # and it's already expired

    assert clock.sleep_calls == []


def test_sleeps_exactly_enough_to_clear_the_oldest_call(monkeypatch):
    clock = _install_fake_clock(monkeypatch)
    limiter = RateLimiter(max_calls=1, period_seconds=10.0)

    limiter.acquire()  # t=0
    clock.now = 4.0
    limiter.acquire()  # oldest call ages out at t=10, so must sleep 6s

    assert clock.sleep_calls == [6.0]
    assert clock.now == 10.0


def test_acquire_is_thread_safe_under_concurrent_use():
    import threading

    limiter = RateLimiter(max_calls=1000, period_seconds=60.0)
    errors = []

    def worker():
        try:
            for _ in range(50):
                limiter.acquire()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(limiter._call_times) == 400


def test_acquire_does_not_deadlock_when_cap_is_hit_concurrently():
    """Workers that hit the cap must sleep WITHOUT holding the lock, else
    one sleeper freezes every other thread (the bug that wedged the
    concurrent embedder). Uses a tiny real window so hitting the cap is
    the common path, and asserts every worker finishes."""
    import threading
    import time as real_time

    limiter = RateLimiter(max_calls=4, period_seconds=0.2)
    errors = []

    def worker():
        try:
            for _ in range(4):
                limiter.acquire()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    start = real_time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)  # deadlock guard: old sleep-under-lock would hang

    assert all(not t.is_alive() for t in threads)  # none stuck
    assert not errors
    assert real_time.monotonic() - start < 15

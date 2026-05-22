"""Sliding window rate limiter — no burst possible."""

import asyncio
import time
from collections import deque


class SlidingWindowRateLimiter:
    def __init__(self, max_calls: int = 10, window_seconds: float = 60.0):
        self.max_calls = max_calls
        self.window = window_seconds
        self._timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            cutoff = now - self.window
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()

            if len(self._timestamps) >= self.max_calls:
                wait_until = self._timestamps[0] + self.window
                sleep_for = wait_until - now
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)
                now = time.monotonic()
                cutoff = now - self.window
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()

            self._timestamps.append(time.monotonic())

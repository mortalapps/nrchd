import asyncio
import time
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from engine.rate_limiter import SlidingWindowRateLimiter


@pytest.mark.asyncio
async def test_allows_up_to_max_calls():
    limiter = SlidingWindowRateLimiter(max_calls=5, window_seconds=60)
    for _ in range(5):
        await limiter.acquire()  # should not block or raise


@pytest.mark.asyncio
async def test_blocks_when_limit_reached():
    """6th call on a limit-5/1s window must wait at least 1 second."""
    limiter = SlidingWindowRateLimiter(max_calls=5, window_seconds=1.0)
    for _ in range(5):
        await limiter.acquire()
    start = time.monotonic()
    await limiter.acquire()  # this must block
    elapsed = time.monotonic() - start
    assert elapsed >= 0.9, f"Expected block of ~1s, got {elapsed:.2f}s"


@pytest.mark.asyncio
async def test_releases_after_window():
    limiter = SlidingWindowRateLimiter(max_calls=3, window_seconds=1.0)
    for _ in range(3):
        await limiter.acquire()
    await asyncio.sleep(1.1)
    # Window has fully passed — these should not block
    start = time.monotonic()
    for _ in range(3):
        await limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed < 0.5, f"Expected fast execution after window, got {elapsed:.2f}s"


@pytest.mark.asyncio
async def test_sliding_no_burst():
    """Sliding window should not allow burst at boundary — calls are spread out."""
    limiter = SlidingWindowRateLimiter(max_calls=3, window_seconds=1.0)
    times = []

    async def one_call():
        await limiter.acquire()
        times.append(time.monotonic())

    await asyncio.gather(*[one_call() for _ in range(6)])
    # First 3 should be fast; calls 4-6 should be spaced out by window
    assert times[3] - times[0] >= 0.9, "Burst detected — sliding window not enforced"


@pytest.mark.asyncio
async def test_concurrent_acquires_serialized():
    """Multiple concurrent callers should all get through eventually."""
    limiter = SlidingWindowRateLimiter(max_calls=10, window_seconds=60)
    results = []

    async def acquire_and_record():
        await limiter.acquire()
        results.append(1)

    await asyncio.gather(*[acquire_and_record() for _ in range(10)])
    assert len(results) == 10

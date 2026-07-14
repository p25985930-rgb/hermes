"""V2.1 targeted tests: sliding-window circuit breaker dimension.

These exercise ONLY the additive sliding-window evaluation, not the full
suite. They must pass without changing count-based behaviour.
"""
import asyncio
import time
import tempfile
import os

import pytest

from hermes_routing.circuit_breaker import CircuitBreaker, CircuitBreakerState, CircuitState
from hermes_routing.models import CircuitBreakerConfig


@pytest.fixture
def cb():
    cfg = CircuitBreakerConfig(
        failure_threshold=100,    # high so count-based NEVER trips; isolates the window
        success_threshold=100,
        timeout_seconds=30.0,
        half_open_max_calls=3,
        window_seconds=60.0,
        window_failure_rate=0.5,  # open at >=50% failure in window
        window_min_calls=10,      # need >=10 windowed calls
    )
    # NOTE: a temp FILE (not ":memory:") is required — _load_state opens a
    # fresh connection per call, and ":memory:" databases are per-connection.
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    os.remove(path)
    breaker = CircuitBreaker(cfg, db_path=path)
    yield breaker
    try:
        os.remove(path)
    except OSError:
        pass


@pytest.mark.asyncio
async def test_window_closed_when_few_samples(cb):
    """Below window_min_calls the window must NOT trip (defers to count-based)."""
    for _ in range(4):
        await cb.async_record_failure("p1", "err")
    allowed, reason = await cb.async_can_execute("p1")
    assert allowed is True, reason  # only 4 samples < min_calls=10


@pytest.mark.asyncio
async def test_window_opens_on_high_failure_rate(cb):
    """With >=10 windowed calls and >=50% failures the window trips OPEN."""
    # 6 failures + 4 successes = 10 calls, 60% failure rate >= 0.5
    for _ in range(6):
        await cb.async_record_failure("p1", "err")
    for _ in range(4):
        await cb.async_record_success("p1")
    allowed, reason = await cb.async_can_execute("p1")
    assert allowed is False, reason
    # Either the window OR the count-based gate tripped OPEN; both are valid.
    assert "open" in reason.lower()


@pytest.mark.asyncio
async def test_window_closed_on_low_failure_rate(cb):
    """>=10 calls but <50% failures stays CLOSED."""
    for _ in range(2):
        await cb.async_record_failure("p1", "err")
    for _ in range(8):
        await cb.async_record_success("p1")
    allowed, _ = await cb.async_can_execute("p1")
    assert allowed is True


@pytest.mark.asyncio
async def test_window_trims_old_events(cb):
    """Events older than window_seconds are dropped from the window."""
    now = time.time()
    # Inject 6 failures at t-120s (outside the 60s window) and 4 successes now.
    st = cb._get_cached_state("p1")
    st.window_failures = [now - 120.0 for _ in range(6)]
    st.window_successes = [now for _ in range(4)]
    cb._trim_window(st, now)
    # The 6 old failures must be trimmed, leaving 4 successes -> 0% rate.
    allowed, reason = await cb.async_can_execute("p1")
    assert allowed is True, reason


@pytest.mark.asyncio
async def test_count_based_still_works():
    """Count-based path is untouched: 5 consecutive failures trips OPEN."""
    import tempfile as _tf
    import os as _os
    fd, path = _tf.mkstemp(suffix=".db")
    _os.close(fd)
    _os.remove(path)
    try:
        cfg = CircuitBreakerConfig(
            failure_threshold=5,      # default count-based threshold
            success_threshold=2,
            timeout_seconds=30.0,
            half_open_max_calls=3,
            window_seconds=0.0,       # disable window so count-based is isolated
            window_failure_rate=0.0,
            window_min_calls=0,
        )
        cb = CircuitBreaker(cfg, db_path=path)
        for _ in range(5):
            await cb.async_record_failure("p1", "err")
        allowed, reason = await cb.async_can_execute("p1")
        assert allowed is False
        assert "open" in reason.lower()
    finally:
        try:
            _os.remove(path)
        except OSError:
            pass


def test_window_dimension_disabled_when_zero():
    """If window_seconds<=0 the window never trips on its own (backward compat)."""
    cfg = CircuitBreakerConfig(window_seconds=0.0, window_failure_rate=0.0, window_min_calls=0)
    cb = CircuitBreaker(cfg, db_path=":memory:")
    st = CircuitBreakerState(provider="p1")
    st.window_failures = [time.time()] * 50
    st.window_successes = []
    should_open, _ = cb._window_should_open(st, time.time())
    assert should_open is False

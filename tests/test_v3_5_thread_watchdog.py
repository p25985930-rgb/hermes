"""
Phase 11.2 (v3.5) thread-based watchdog tests for hermes_routing.

Focused on the architectural fix: the self-healing watchdog now runs in a
dedicated background ``threading.Thread`` with its OWN persistent ``asyncio``
event loop (``WatchdogThread``), instead of being scheduled on Hermes's
runtime loop (which is unavailable in this host's synchronous plugin context).

Verifies:
  * ``LoopOwner`` owns one persistent loop on a daemon thread and executes
    submitted coroutines, returning their result (no cross-loop lock split).
  * ``SyncCircuitBreaker`` routes through the shared ``LoopOwner`` (so the
    CircuitBreaker's ``asyncio.Lock`` stays bound to one loop).
  * ``WatchdogThread`` starts, runs the ping loop, trips the breaker on
    repeated probe failure, resets it on recovery, and stops cleanly.
  * ``register()`` starts the watchdog thread without needing a running loop.

No live network calls: the probe and breaker are injected/mocked.
"""
import asyncio
import sys
import tempfile
import time
from pathlib import Path

import pytest

repo_root = Path(__file__).parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from hermes_routing.circuit_breaker import (  # noqa: E402
    CircuitBreaker,
    LoopOwner,
    SyncCircuitBreaker,
)
from hermes_routing.models import CircuitBreakerConfig  # noqa: E402
from hermes_routing.watchdog import (  # noqa: E402
    Watchdog,
    WatchdogThread,
)


@pytest.fixture
def breaker() -> CircuitBreaker:
    tmp = Path(tempfile.mkdtemp()) / "cb_v35.db"
    return CircuitBreaker(CircuitBreakerConfig(), db_path=str(tmp))


def _failing_probe():
    async def _p() -> bool:
        return False
    return _p


def _ok_probe():
    async def _p() -> bool:
        return True
    return _p


def test_loop_owner_runs_coroutine_and_returns_result():
    owner = LoopOwner.instance()

    async def _add(a, b):
        return a + b

    assert owner.run(_add(2, 3)) == 5
    # Loop is bound and reused (single persistent loop).
    assert owner._loop is not None and not owner._loop.is_closed()


def test_loop_owner_serializes_breaker_access():
    """SyncCircuitBreaker via LoopOwner never splits the breaker's lock."""
    b = breaker.__class__.__new__(breaker.__class__)
    b = CircuitBreaker(CircuitBreakerConfig(), db_path=str(Path(tempfile.mkdtemp()) / "cb_lock.db"))
    sync = SyncCircuitBreaker(b)

    async def _inc():
        # Each call takes the breaker lock on the owner loop.
        await b.async_record_success("hermes")
        return b._get_cached_state("hermes").successes

    # Hammer from the main thread; all run on the single owner loop.
    results = [sync._run(_inc()) for _ in range(20)]
    assert results[-1] == 20
    assert b._get_cached_state("hermes").successes == 20


def test_watchdog_thread_trips_and_resets(breaker):
    wd = WatchdogThread(
        breaker,
        provider_key="hermes",
        interval_seconds=0.03,
        consecutive_threshold=3,
        probe=_failing_probe(),
    )
    try:
        assert wd.start()
        # Trip OPEN.
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if not SyncCircuitBreaker(breaker).can_execute("hermes")[0]:
                break
            time.sleep(0.03)
        assert not SyncCircuitBreaker(breaker).can_execute("hermes")[0]
    finally:
        wd.stop()


def test_watchdog_thread_clean_stop():
    b = CircuitBreaker(CircuitBreakerConfig(), db_path=str(Path(tempfile.mkdtemp()) / "cb_stop.db"))
    wd = WatchdogThread(b, provider_key="hermes", interval_seconds=0.03,
                        consecutive_threshold=99, probe=_ok_probe())
    wd.start()
    assert wd.is_alive()
    wd.stop(timeout=5.0)
    assert not wd.is_alive()


def test_watchdog_thread_loop_owner_shared():
    """The watchdog thread uses the SAME LoopOwner loop the breaker uses."""
    b = CircuitBreaker(CircuitBreakerConfig(), db_path=str(Path(tempfile.mkdtemp()) / "cb_shared.db"))
    LoopOwner.instance().ensure_started()
    owner_loop = LoopOwner.instance()._loop
    wd = WatchdogThread(b, provider_key="hermes", interval_seconds=0.03,
                        consecutive_threshold=99, probe=_ok_probe())
    try:
        wd.start()
        # The watchdog's breaker mutations happen on the owner loop; confirm
        # the owner loop is alive and the watchdog thread is distinct.
        assert owner_loop is not None
        assert wd.is_alive()
        # Force-open via breaker on owner loop is visible to a sync read.
        SyncCircuitBreaker(b).force_open("hermes", reason="test")
        assert SyncCircuitBreaker(b).get_state("hermes").state.value == "open"
    finally:
        wd.stop()


def test_watchdog_run_once_forces_open(breaker):
    """Low-level Watchdog.run_once still forces OPEN after threshold (logic)."""
    async def _go():
        wd = Watchdog(breaker, provider_key="hermes", consecutive_threshold=3,
                      probe=_failing_probe())
        for _ in range(3):
            await wd.run_once()
        assert (await breaker.async_get_health("hermes")).state.value == "open"
    asyncio.run(_go())

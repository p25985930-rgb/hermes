"""
Phase 19 (v4.1.0) — CircuitBreaker startup persistence test.

Proves that breaker state survives a simulated process restart:
  * A provider that was OPEN before the restart stays OPEN afterwards
    (and does NOT immediately flip to HALF_OPEN on the first can_execute check).
  * A CLOSED provider stays CLOSED.

The "restart" is simulated by discarding the in-memory CircuitBreaker object
and instantiating a brand-new one against the SAME sqlite db_path, then calling
the new ``restore_startup_state()`` entry point that ``HermesRoutingPlugin``
invokes at registration time.
"""
from __future__ import annotations

import asyncio
import os
import tempfile

import pytest

from hermes_routing.circuit_breaker import CircuitBreaker, CircuitState
from hermes_routing.models import CircuitBreakerConfig


def _new_breaker(db_path: str) -> CircuitBreaker:
    cfg = CircuitBreakerConfig(
        failure_threshold=5,
        success_threshold=2,
        # Long timeout so the assertion about "stays OPEN immediately after
        # restart" is unambiguous regardless of wall-clock drift.
        timeout_seconds=30.0,
        half_open_max_calls=3,
        window_seconds=0.0,  # disable sliding-window so the test is deterministic
    )
    return CircuitBreaker(cfg, db_path=db_path)


@pytest.fixture
def db_path():
    fd, path = tempfile.mkstemp(suffix=".db", prefix="cb_restart_")
    os.close(fd)
    os.remove(path)  # let the breaker create it
    yield path
    # The global LoopOwner daemon thread may briefly hold the sqlite file on
    # Windows; stop it and retry the cleanup so teardown is reliable. Reset its
    # shutdown flag afterwards so the singleton remains usable for later tests.
    try:
        from hermes_routing.circuit_breaker import LoopOwner

        LoopOwner.instance().stop()
        LoopOwner._shutdown = False
    except Exception:
        pass
    import time

    for _ in range(10):
        try:
            if os.path.exists(path):
                os.remove(path)
            for suffix in ("-journal", "-wal", "-shm"):
                p = path + suffix
                if os.path.exists(p):
                    os.remove(p)
            break
        except PermissionError:
            time.sleep(0.1)



def test_open_state_survives_restart(db_path: str) -> None:
    """A provider OPEN before restart must read OPEN after re-instantiation."""
    # --- Session 1: force the breaker OPEN and persist it ---------------
    cb1 = _new_breaker(db_path)

    async def _force_open() -> None:
        await cb1.async_force_open("p1", reason="test forced open")

    asyncio.run(_force_open())
    del cb1  # simulate process teardown

    # --- Session 2: brand new breaker on the same DB (restart) ----------
    cb2 = _new_breaker(db_path)

    async def _restore_and_check() -> tuple[CircuitState, tuple[bool, str]]:
        await cb2.restore_startup_state()
        state = (await cb2.async_get_state("p1")).state
        # First decision after restart: must still be OPEN (no immediate
        # HALF_OPEN flip).
        allowed, reason = await cb2.async_can_execute("p1")
        return state, (allowed, reason)

    state, (allowed, reason) = asyncio.run(_restore_and_check())

    assert state == CircuitState.OPEN, f"expected OPEN after restart, got {state}"
    assert allowed is False, (
        f"OPEN breaker must reject after restart; got allowed={allowed} ({reason})"
    )
    assert "open" in reason.lower(), f"expected open reason, got {reason!r}"


def test_closed_state_survives_restart(db_path: str) -> None:
    """A CLOSED provider stays CLOSED across restart (no spurious trip)."""
    cb1 = _new_breaker(db_path)

    async def _seed() -> None:
        # Touch the provider so it is persisted as CLOSED.
        await cb1.async_can_execute("p2")

    asyncio.run(_seed())
    del cb1

    cb2 = _new_breaker(db_path)

    async def _restore_and_check() -> CircuitState:
        await cb2.restore_startup_state()
        return (await cb2.async_get_state("p2")).state

    state = asyncio.run(_restore_and_check())
    assert state == CircuitState.CLOSED, f"expected CLOSED after restart, got {state}"


def test_open_last_failure_reset_to_process_start(db_path: str) -> None:
    """OPEN restore must reset last_failure so the half-open clock restarts.

    Without this, an OPEN provider whose prior last_failure was already older
    than timeout_seconds would flip to HALF_OPEN on the very first check.
    """
    import time

    cb1 = _new_breaker(db_path)

    async def _force_open() -> None:
        await cb1.async_force_open("p1", reason="test")

    asyncio.run(_force_open())
    del cb1

    cb2 = _new_breaker(db_path)

    async def _restore() -> float:
        await cb2.restore_startup_state()
        st = await cb2.async_get_state("p1")
        return st.last_failure

    restored_last_failure = asyncio.run(_restore())
    # The restored last_failure should be ~now (process start of session 2),
    # i.e. well within timeout_seconds. If it had NOT been reset, the value
    # would be from session 1 and already older than the 30s timeout.
    assert time.time() - restored_last_failure < 5.0, (
        f"OPEN last_failure was not reset to process start: {restored_last_failure}"
    )

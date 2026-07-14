"""Reproduction harness for RELEASE_NOTES risk R2 (SyncCircuitBreaker cross-loop).

Background
----------
RUNTIME_INVARIANTS §7 / RELEASE_NOTES §4-R2 document an *accepted* risk: when a
feedback hook runs on a worker thread whose asyncio loop differs from the loop
that originally bound ``CircuitBreaker._lock`` (an ``asyncio.Lock``), ``_run``
can raise "bound to a different event loop". The adapter hooks swallow this, so
circuit-breaker feedback can silently skip — meaning a real provider failure is
never recorded and the breaker never trips under parallel workers.

This is exactly the failure mode that matters now that Kanban dispatches
parallel workers through OmniRoute.

Reproduction (deterministic)
----------------------------
``SyncCircuitBreaker._run`` only takes the worker-thread fork when
``asyncio.get_running_loop()`` succeeds on the calling thread. So we must call
``record_failure`` WHILE a running loop exists on the calling thread. The
CircuitBreaker's ``asyncio.Lock`` was created (bound) to a *different* loop
which we then close — reproducing the documented cross-loop state. The driver
coroutine then awaits the lock on yet another (per-thread) loop and hits the
"different event loop" error, which the hook swallows.

We assert the failure is NOT recorded (consecutive_failures == 0). That is the
observable R2 impact and FAILS on current code, proving the risk is live.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

# Test against the SOURCE tree (same trick as test_concurrency_attribution.py)
# so a future fix in circuit_breaker.py is picked up here.
_repo = Path("C:/Users/aiaio/.hermes/plugins/hermes_routing")
sys.path.insert(0, str(_repo / "hermes_routing"))

from hermes_routing.circuit_breaker import CircuitBreaker, SyncCircuitBreaker  # noqa: E402
from hermes_routing.models import CircuitBreakerConfig  # noqa: E402

db_path = str(_repo / "tests" / "_r2_repro_cb.db")


def _make_cb() -> CircuitBreaker:
    cfg = CircuitBreakerConfig(
        failure_threshold=1,
        success_threshold=1,
        timeout_seconds=30,
        half_open_max_calls=1,
    )
    return CircuitBreaker(cfg, db_path=db_path)


def _read_state(cb: CircuitBreaker, provider: str):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(cb.async_get_state(provider))
    finally:
        loop.close()


def test_r2_failure_dropped_under_cross_loop(tmp_path):
    """Drive record_failure from inside a running loop while the CB lock is
    bound to a *closed* loop (the documented R2 state). On current code the
    cross-loop error is swallowed and the failure is NOT recorded.

    Fails on current code (consecutive_failures == 0) => R2 is live.
    """
    # 1) Build the CB inside loop L0 so its asyncio.Lock binds to L0, then
    #    CLOSE L0 (the documented "bound to a different event loop" state).
    l0 = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(l0)
        cb = _make_cb()
    finally:
        l0.close()
    asyncio.set_event_loop(None)

    sync = SyncCircuitBreaker(cb)

    raised = None
    # 2) Provide a RUNNING loop on the calling thread and call the SYNC wrapper
    #    directly from inside it, so _run takes the worker-thread fork.
    async def _drive():
        try:
            sync.record_failure("hermes", "injected test failure")
        except Exception as exc:  # noqa: BLE001 - capture root cause
            nonlocal raised
            raised = exc

    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        loop.run_until_complete(_drive())
    finally:
        asyncio.set_event_loop(None)
        loop.close()

    state = _read_state(cb, "hermes")

    # Log the root cause for visibility.
    if raised is not None:
        print(f"\nR2 root cause exception: {type(raised).__name__}: {raised}")

    # Observable impact: the failure must be recorded. Under R2 it is dropped.
    assert state.consecutive_failures >= 1, (
        "R2 reproduced: record_failure was swallowed (or raised "
        f"'different event loop') and NOT recorded; "
        f"consecutive_failures={state.consecutive_failures}, raised={raised!r}"
    )


def test_r2_success_dropped_under_cross_loop(tmp_path):
    """Same cross-loop state for record_success — the circuit-breaker must
    still persist a success. Fails on current code if swallowed."""
    l0 = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(l0)
        cb = _make_cb()
    finally:
        l0.close()
    asyncio.set_event_loop(None)

    sync = SyncCircuitBreaker(cb)

    raised = None

    async def _drive():
        try:
            sync.record_success("hermes")
        except Exception as exc:  # noqa: BLE001
            nonlocal raised
            raised = exc

    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        loop.run_until_complete(_drive())
    finally:
        asyncio.set_event_loop(None)
        loop.close()

    state = _read_state(cb, "hermes")
    if raised is not None:
        print(f"\nR2 root cause (success) exception: {type(raised).__name__}: {raised}")
    assert state.successes >= 1, (
        "R2 reproduced (success path): record_success swallowed; "
        f"successes={state.successes}, raised={raised!r}"
    )

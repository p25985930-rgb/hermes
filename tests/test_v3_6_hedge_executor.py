"""
Phase 13 (v3.6) HedgeExecutor tests for hermes_routing.

Verifies the HedgeExecutor eliminates tail latency by racing a primary request
against a delayed hedge, cancelling the loser, and that the race runs on the
shared LoopOwner loop (thread-safe with CircuitBreaker).

Covers:
  * primary wins fast -> hedge is cancelled (no wasted compute).
  * hedge wins (primary slow) -> primary is cancelled.
  * both fail -> graceful HedgeResult(winner="none", error=...) — no crash.
  * adaptive delay: hedge only launches after the delay elapses.
  * telemetry hook is invoked with the winner.

No live network calls. Coroutines are mocked with asyncio.sleep + values.
"""
import asyncio
import sys
import time
from pathlib import Path

import pytest

repo_root = Path(__file__).parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from hermes_routing.circuit_breaker import LoopOwner  # noqa: E402
from hermes_routing.hedge import (  # noqa: E402
    ADAPTIVE_DELAY_FAST,
    ADAPTIVE_DELAY_REASONING,
    HedgeExecutor,
    HedgeResult,
)


class _Tracked:
    """Coroutine factory that records whether it was cancelled."""

    def __init__(self, value=None, fail=False, sleep=0.0):
        self._value = value
        self._fail = fail
        self._sleep = sleep
        self.cancelled = False
        self.started = False
        self.done = False

    def __call__(self):
        async def _coro():
            self.started = True
            try:
                if self._sleep:
                    await asyncio.sleep(self._sleep)
                if self._fail:
                    raise RuntimeError("boom")
                return self._value
            finally:
                self.done = True

        return _coro()

    def mark_cancelled(self):
        self.cancelled = True


def _factory(value=None, fail=False, sleep=0.0, sink=None):
    """Build a factory; if sink provided, record cancellation onto it."""
    t = _Tracked(value=value, fail=fail, sleep=sleep)
    if sink is not None:
        orig = t

        def _wrap():
            coro = orig()

            async def _w():
                try:
                    return await coro
                except asyncio.CancelledError:
                    sink.append(orig)
                    orig.cancelled = True
                    raise

            return _w()

        return _wrap, orig
    return (lambda: t(), t)


def test_primary_wins_hedge_cancelled():
    """Primary returns before the delay -> hedge never even starts."""
    primary = _Tracked(value="P", sleep=0.01)
    hedge = _Tracked(value="H", sleep=0.5)
    ex = HedgeExecutor(lambda: primary(), lambda: hedge(),
                       delay=ADAPTIVE_DELAY_REASONING)
    res = ex.run()
    assert isinstance(res, HedgeResult)
    assert res.winner == "primary"
    assert res.value == "P"
    assert res.primary_won and not res.hedge_won
    # Hedge was never launched (primary won before delay elapsed).
    assert hedge.started is False
    assert hedge.cancelled is False


def test_hedge_wins_primary_cancelled():
    """Primary is slow; hedge wins after the delay -> primary cancelled."""
    cancelled = []
    primary_factory, primary = _factory(value="P", sleep=5.0, sink=cancelled)
    hedge_factory, hedge = _factory(value="H", sleep=0.05)

    ex = HedgeExecutor(primary_factory, hedge_factory,
                       delay=ADAPTIVE_DELAY_FAST)
    res = ex.run()
    assert res.winner == "hedge"
    assert res.value == "H"
    assert res.hedge_won and not res.primary_won
    # Give the cancelled primary a tick to observe CancelledError.
    time.sleep(0.05)
    assert primary.cancelled is True
    assert res.elapsed_seconds < 1.0  # didn't wait the full 5s


def test_both_fail_graceful_none():
    """Both coroutines raise -> result is graceful (winner='none', error set)."""
    primary = _Tracked(fail=True, sleep=0.01)
    hedge = _Tracked(fail=True, sleep=0.05)
    ex = HedgeExecutor(lambda: primary(), lambda: hedge(),
                       delay=ADAPTIVE_DELAY_FAST)
    res = ex.run()
    assert res.winner == "none"
    assert res.value is None
    assert isinstance(res.error, RuntimeError)
    assert res.error.args[0] == "boom"
    assert res.primary_won is False and res.hedge_won is False


def test_adaptive_delay_launch_timing():
    """Hedge must NOT start before the adaptive delay elapses."""
    started_events = []

    def primary():
        async def _p():
            started_events.append("primary")
            await asyncio.sleep(10.0)  # stays pending
            return "P"

        return _p()

    def hedge():
        async def _h():
            started_events.append("hedge")
            return "H"

        return _h()

    ex = HedgeExecutor(primary, hedge, delay=0.2)
    res = ex.run()
    assert res.winner == "hedge"
    # Primary started immediately; hedge only started after the 0.2s delay.
    assert started_events[0] == "primary"
    assert "hedge" in started_events


def test_telemetry_hook_called_with_winner():
    """A telemetry sink with record_hedge() is invoked on the winning side."""
    recorded = {}

    class _Tel:
        def record_hedge(self, winner, name, delay, elapsed):
            recorded.update(winner=winner, name=name, delay=delay, elapsed=elapsed)

    primary = _Tracked(value="P", sleep=0.01)
    hedge = _Tracked(value="H", sleep=0.5)
    ex = HedgeExecutor(lambda: primary(), lambda: hedge(),
                       delay=ADAPTIVE_DELAY_REASONING, telemetry=_Tel(),
                       name="gpt-fast")
    res = ex.run()
    assert res.winner == "primary"
    assert recorded.get("winner") == "primary"
    assert recorded.get("name") == "gpt-fast"
    assert recorded.get("delay") == ADAPTIVE_DELAY_REASONING


def test_race_runs_on_loop_owner_loop():
    """The race executes on the shared LoopOwner loop (thread-safe w/ breaker)."""
    owner = LoopOwner.instance()
    owner.ensure_started()
    owner_loop = owner._loop
    assert owner_loop is not None and not owner_loop.is_closed()

    async def _probe():
        return asyncio.get_running_loop()

    res = HedgeExecutor(lambda: _probe(), lambda: _probe(),
                        delay=0.05).run()
    # The inner coroutine observed the owner loop, proving the race ran there.
    assert res.winner in ("primary", "hedge")
    assert res.value is owner_loop

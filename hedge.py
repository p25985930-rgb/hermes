"""
hermes_routing/hedge.py — HedgeExecutor (Phase 13, v3.6).

Eliminates tail latency by racing a *primary* request against a *delayed
hedge* request. Whoever returns first wins; the loser is cancelled
immediately so we don't waste tokens / compute on a request we won't use.

Thread-safety contract (v3.5 / v3.6)
------------------------------------
All CircuitBreaker access in this plugin is funnelled through the single
shared ``LoopOwner`` event loop (see ``circuit_breaker.LoopOwner``). The
breaker's ``asyncio.Lock`` must be bound to exactly ONE loop for the whole
process, so the hedge *race itself* must run on that same loop. Therefore the
race coroutine is submitted to ``LoopOwner.instance().run(coro)`` rather than
``asyncio.run`` or a loop owned by the caller. That guarantees primary, hedge,
and any breaker mutation they trigger all execute on the owner loop.

Design
------
* The caller supplies *coroutine factories* (``Callable[[], Awaitable[T]]``),
  not bare coroutines. This lets the executor control when the hedge coroutine
  is created (after the adaptive delay) and avoids "coroutine was already
  awaited" errors if a coroutine object is built too early.
* ``HedgeExecutor.run()`` is SYNCHRONOUS (returns ``HedgeResult``). Internally
  it submits the race to the owner loop and blocks for the result, exactly
  like ``SyncCircuitBreaker``. Async callers can ``await`` the public
  ``race()`` coroutine directly if they already own a loop.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from .circuit_breaker import LoopOwner

log = logging.getLogger("hermes.routing.hedge")

T = TypeVar("T")

# Adaptive hedge delays by model class (seconds). Fast models need a small
# window; reasoning models have long tails so we wait longer before hedging.
ADAPTIVE_DELAY_FAST = 0.8
ADAPTIVE_DELAY_REASONING = 3.0


@dataclass
class HedgeResult(Generic[T]):
    """Outcome of a hedged race."""

    winner: str  # "primary", "hedge", or "none"
    value: T | None = None
    error: Exception | None = None
    primary_won: bool = False
    hedge_won: bool = False
    elapsed_seconds: float = 0.0
    # Telemetry-friendly extras.
    metadata: dict[str, Any] = field(default_factory=dict)


class HedgeExecutor(Generic[T]):
    """Race a primary request against a delayed hedge request.

    Parameters
    ----------
    primary:
        Zero-arg callable returning the primary coroutine.
    hedge:
        Zero-arg callable returning the hedge coroutine. Ignored if the race
        finishes before ``delay`` elapses.
    delay:
        Seconds to wait before launching the hedge. Adaptive: use
        ``ADAPTIVE_DELAY_FAST`` for fast models, ``ADAPTIVE_DELAY_REASONING``
        for reasoning models.
    owner:
        The ``LoopOwner`` singleton to run the race on. Defaults to
        ``LoopOwner.instance()`` so the breaker's lock stays correctly bound.
    telemetry:
        Optional telemetry sink with a ``record_hedge(winner, ...)``-style
        callable. When provided, the winner is reported for observability.
    name:
        Optional label for logs/telemetry (e.g. the provider+model).
    """

    def __init__(
        self,
        primary: Callable[[], Awaitable[T]],
        hedge: Callable[[], Awaitable[T]],
        delay: float = ADAPTIVE_DELAY_FAST,
        owner: LoopOwner | None = None,
        telemetry: Any | None = None,
        name: str = "hedge",
    ) -> None:
        if delay < 0:
            raise ValueError(f"hedge delay must be >= 0, got {delay!r}")
        self._primary_factory = primary
        self._hedge_factory = hedge
        self._delay = delay
        self._owner = owner or LoopOwner.instance()
        self._telemetry = telemetry
        self._name = name

    # ── Public synchronous entry point (mirrors SyncCircuitBreaker) ──────────
    def run(self) -> HedgeResult[T]:
        """Run the race on the shared LoopOwner loop; block for the result.

        Safe to call from a synchronous (loop-less) context — the same context
        the v3.5 plugin adapter runs in.
        """
        return self._owner.run(self.race())

    # ── The race coroutine (executes ENTIRELY on the owner loop) ────────────
    async def race(self) -> HedgeResult[T]:
        """Cancel-the-loser race using ``asyncio.wait(FIRST_COMPLETED)``.

        Primary starts immediately. After ``self._delay`` seconds a hedge
        coroutine is launched. The first to complete wins; the other (if still
        pending) is cancelled. If BOTH fail, the primary's exception (or the
        hedge's if primary never started) is captured and ``winner="none"``.
        """
        started = time.monotonic()
        primary_task: asyncio.Task[T] = asyncio.ensure_future(self._primary_factory())
        hedge_task: asyncio.Task[T] | None = None

        try:
            # Wait for the primary OR the hedge-delay to elapse.
            delay_task: asyncio.Task[None] = asyncio.ensure_future(
                asyncio.sleep(self._delay)
            )
            done, _ = await asyncio.wait(
                {primary_task, delay_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            if primary_task in done:
                # Primary already won before the hedge delay elapsed.
                return self._finish(primary_task, None, True, started)

            # Primary still pending after the delay -> launch the hedge.
            hedge_task = asyncio.ensure_future(self._hedge_factory())

            done2, _ = await asyncio.wait(
                {primary_task, hedge_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            if primary_task in done2:
                return self._finish(primary_task, hedge_task, True, started)
            return self._finish(hedge_task, primary_task, False, started)
        except Exception as exc:  # defensive: never leave dangling tasks
            log.warning(f"[hedge:{self._name}] race raised: {exc!r}")
            self._cancel(primary_task)
            if hedge_task is not None:
                self._cancel(hedge_task)
            return self._result("none", None, exc, started)

    # ── Internal helpers ────────────────────────────────────────────────────
    def _finish(
        self,
        winner_task: asyncio.Task[T],
        loser_task: asyncio.Task[T] | None,
        winner_is_primary: bool,
        started: float,
    ) -> HedgeResult[T]:
        # Cancel the loser (or any still-pending loser) immediately.
        if loser_task is not None:
            self._cancel(loser_task)
        # Defensively cancel the winner if it is somehow still pending.
        if not winner_task.done():
            self._cancel(winner_task)

        if winner_task.exception() is not None:
            # The first-to-finish task actually raised. Report a graceful
            # "none" with the error instead of propagating into the caller.
            exc = winner_task.exception()
            log.warning(f"[hedge:{self._name}] winner failed: {exc!r}")
            return self._result("none", None, exc, started)

        value = winner_task.result()
        winner = "primary" if winner_is_primary else "hedge"
        return self._result(winner, value, None, started)

    def _result(
        self,
        winner: str,
        value: T | None,
        error: Exception | None,
        started: float,
    ) -> HedgeResult[T]:
        elapsed = time.monotonic() - started
        result = HedgeResult(
            winner=winner,
            value=value,
            error=error,
            primary_won=(winner == "primary"),
            hedge_won=(winner == "hedge"),
            elapsed_seconds=elapsed,
            metadata={
                "delay": self._delay,
                "name": self._name,
            },
        )
        if self._telemetry is not None and hasattr(self._telemetry, "record_hedge"):
            try:
                self._telemetry.record_hedge(
                    winner=winner,
                    name=self._name,
                    delay=self._delay,
                    elapsed=elapsed,
                )
            except Exception as exc:  # telemetry must never break the request
                log.debug(f"[hedge:{self._name}] telemetry record failed: {exc!r}")
        elif winner != "none":
            log.info(
                f"[hedge:{self._name}] winner={winner} "
                f"delay={self._delay:.2f}s elapsed={elapsed:.3f}s"
            )
        return result

    @staticmethod
    def _cancel(task: asyncio.Task | None) -> None:
        if task is not None and not task.done():
            task.cancel()

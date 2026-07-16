"""
hermes_routing/hedge.py — HedgeExecutor (Phase 13, v3.6 → v3.8 Gate 3).

Eliminates tail latency by racing a *primary* request against a *delayed
hedge* request. Whoever returns first wins; the loser is terminated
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

Gate 3 (v3.8) — deterministic loser kill
-----------------------------------------
Constraint 1 (Gate 1 audit): ``asyncio.Task.cancel()`` does NOT close the
underlying httpx socket. The loser's TCP connection leaks.

Constraint 2 (Gate 1 audit): the only correct way to kill the in-flight loser
at the transport layer is ``agent._abort_request_openai_client(client)``,
which performs ``sock.shutdown(socket.SHUT_RDWR)`` on the client's live
sockets.

Therefore the executor now accepts an ``abort_fn`` (a callable taking the
loser's client object and tearing down its sockets) plus the client objects
associated with each racer. When provided, the loser is killed via
``abort_fn(loser_client)`` INSTEAD of ``task.cancel()``. For backward
compatibility (callers that don't pass ``abort_fn``/clients), the old
``_cancel`` fallback is retained.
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
    abort_fn:
        Gate 3 — optional callable ``(client) -> None`` that deterministically
        tears down the loser's TCP sockets (e.g.
        ``agent._abort_request_openai_client``). When provided, the loser is
        killed via ``abort_fn(loser_client)`` instead of ``task.cancel()``.
    primary_client:
        The client object associated with the primary racer (passed to
        ``abort_fn`` if primary loses). May be ``None``.
    hedge_client:
        The client object associated with the hedge racer (passed to
        ``abort_fn`` if hedge loses). May be ``None``.
    """

    def __init__(
        self,
        primary: Callable[[], Awaitable[T]],
        hedge: Callable[[], Awaitable[T]],
        delay: float = ADAPTIVE_DELAY_FAST,
        owner: LoopOwner | None = None,
        telemetry: Any | None = None,
        name: str = "hedge",
        abort_fn: Callable[[Any], None] | None = None,
        primary_client: Any | None = None,
        hedge_client: Any | None = None,
    ) -> None:
        if delay < 0:
            raise ValueError(f"hedge delay must be >= 0, got {delay!r}")
        self._primary_factory = primary
        self._hedge_factory = hedge
        self._delay = delay
        self._owner = owner or LoopOwner.instance()
        self._telemetry = telemetry
        self._name = name
        # Gate 3: deterministic loser kill.
        self._abort_fn = abort_fn
        self._primary_client = primary_client
        self._hedge_client = hedge_client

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
        pending) is terminated. If BOTH fail, the primary's exception (or the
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
            self._abort_or_cancel(primary_task, self._primary_client)
            if hedge_task is not None:
                self._abort_or_cancel(hedge_task, self._hedge_client)
            return self._result("none", None, exc, started)

    # ── Internal helpers ────────────────────────────────────────────────────
    def _finish(
        self,
        winner_task: asyncio.Task[T],
        loser_task: asyncio.Task[T] | None,
        winner_is_primary: bool,
        started: float,
    ) -> HedgeResult[T]:
        # Terminate the loser (or any still-pending loser) IMMEDIATELY.
        # Gate 3: prefer abort_fn(loser_client) for a deterministic socket
        # teardown; fall back to task.cancel() only when no abort_fn is set.
        if loser_task is not None:
            loser_client = (
                self._hedge_client if winner_is_primary else self._primary_client
            )
            self._abort_or_cancel(loser_task, loser_client)
        # Defensively terminate the winner if it is somehow still pending.
        if not winner_task.done():
            winner_client = (
                self._primary_client if winner_is_primary else self._hedge_client
            )
            self._abort_or_cancel(winner_task, winner_client)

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

    # ── Gate 3 loser-kill: abort_fn OR fallback cancel ─────────────────────
    def _abort_or_cancel(
        self, task: asyncio.Task | None, client: Any | None
    ) -> None:
        """Terminate an in-flight loser task.

        When ``abort_fn`` is configured we call ``abort_fn(client)`` to
        deterministically shut down the loser's TCP sockets (Constraint 2).
        Otherwise we fall back to ``task.cancel()`` (legacy behaviour).
        """
        if self._abort_fn is not None and client is not None:
            try:
                self._abort_fn(client)
                log.debug(
                    f"[hedge:{self._name}] abort_fn called on loser client "
                    f"{type(client).__name__}"
                )
            except Exception as exc:  # abort must never break the winner path
                log.warning(f"[hedge:{self._name}] abort_fn raised: {exc!r}")
        self._cancel(task)

    @staticmethod
    def _cancel(task: asyncio.Task | None) -> None:
        if task is not None and not task.done():
            task.cancel()

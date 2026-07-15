"""
hermes_routing/watchdog.py — Self-healing proactive health watchdog (Phase 7).

A background asyncio task that probes the *primary cloud* endpoint on a fixed
interval and proactively forces the CircuitBreaker OPEN when the cloud is
unreachable (so Hermes Core's reactive fallback to the local llama-server at
127.0.0.1:8080 engages) and resets it to CLOSED when the cloud recovers.

This is strictly additive: it does not change any existing breaker transition.
It only *forces* OPEN (via CircuitBreaker.async_force_open, a Phase 7 addition)
or *resets* to CLOSED (via CircuitBreaker.async_reset) based on the watchdog's
own probe — a health signal independent of live-traffic failures recorded by the
adapter feedback hooks.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

log = logging.getLogger("hermes.routing.watchdog")

# Defaults mirror the Phase 7 directive.
DEFAULT_ENDPOINT = "http://localhost:20128/v1/models"
DEFAULT_PROVIDER_KEY = "hermes"  # the live primary provider in the plugin namespace
DEFAULT_INTERVAL_SECONDS = 60.0
DEFAULT_CONSECUTIVE_THRESHOLD = 3
DEFAULT_PROBE_TIMEOUT_SECONDS = 5.0


async def _default_probe(
    endpoint: str, timeout: float, client: httpx.AsyncClient | None = None
) -> bool:
    """Return True iff the endpoint responds 2xx (OpenAI /models shape)."""
    own_client = client is None
    cl = client or httpx.AsyncClient(timeout=timeout)
    try:
        resp = await cl.get(endpoint)
        return 200 <= resp.status_code < 300
    except Exception as exc:  # network error / timeout / invalid URL
        log.debug(f"[watchdog] probe to {endpoint} failed: {exc!r}")
        return False
    finally:
        if own_client:
            await cl.aclose()


class Watchdog:
    """Proactive health watchdog for one primary provider's CircuitBreaker."""

    def __init__(
        self,
        circuit_breaker: Any,
        provider_key: str = DEFAULT_PROVIDER_KEY,
        endpoint: str = DEFAULT_ENDPOINT,
        interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
        consecutive_threshold: int = DEFAULT_CONSECUTIVE_THRESHOLD,
        probe_timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
        probe: Callable[[], Awaitable[bool]] | None = None,
    ) -> None:
        self.cb = circuit_breaker
        self.provider_key = provider_key
        self.endpoint = endpoint
        self.interval_seconds = interval_seconds
        self.threshold = consecutive_threshold
        self.probe_timeout = probe_timeout_seconds
        # Injectable probe for tests; otherwise the real HTTP probe.
        self._probe = probe or (
            lambda: _default_probe(self.endpoint, self.probe_timeout)
        )
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._stop = asyncio.Event()
        self._runs = 0

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    @property
    def consecutive_successes(self) -> int:
        return self._consecutive_successes

    async def _current_state(self):
        health = await self.cb.async_get_health(self.provider_key)
        return health.state

    async def probe_once(self) -> bool:
        """Perform a single probe; callers decide what to do with the result."""
        return await self._probe()

    async def run_once(self) -> bool:
        """One watch cycle: probe, update counters, force/reset the breaker."""
        ok = await self._probe()
        self._runs += 1
        if ok:
            self._consecutive_successes += 1
            self._consecutive_failures = 0
        else:
            self._consecutive_failures += 1
            self._consecutive_successes = 0

        try:
            state = await self._current_state()
        except Exception as exc:
            log.warning(f"[watchdog] could not read breaker state: {exc}")
            state = None

        if (
            self._consecutive_failures >= self.threshold
            and state is not None
            and state.value != "open"
        ):
            await self.cb.async_force_open(
                self.provider_key,
                reason=f"watchdog: {self._consecutive_failures} consecutive probe failures",
            )
            log.warning(
                f"[watchdog] forced CircuitBreaker OPEN for '{self.provider_key}' "
                f"after {self._consecutive_failures} probe failures."
            )
        elif (
            self._consecutive_successes >= self.threshold
            and state is not None
            and state.value != "closed"
        ):
            await self.cb.async_reset(self.provider_key)
            log.info(
                f"[watchdog] reset CircuitBreaker to CLOSED for '{self.provider_key}' "
                f"after {self._consecutive_successes} probe successes."
            )
        return ok

    async def run(self) -> None:
        """Main loop. Sleeps ``interval_seconds`` between cycles until stopped."""
        log.info(
            f"[watchdog] started: endpoint={self.endpoint} provider={self.provider_key} "
            f"interval={self.interval_seconds}s threshold={self.threshold}"
        )
        while not self._stop.is_set():
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # never let the loop die
                log.warning(f"[watchdog] run_once error: {exc}")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_seconds)
            except asyncio.TimeoutError:
                pass  # timed out -> next cycle

    def stop(self) -> None:
        self._stop.set()


def start_watchdog(
    circuit_breaker: Any,
    provider_key: str = DEFAULT_PROVIDER_KEY,
    endpoint: str = DEFAULT_ENDPOINT,
    interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
    consecutive_threshold: int = DEFAULT_CONSECUTIVE_THRESHOLD,
    probe_timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    probe: Callable[[], Awaitable[bool]] | None = None,
) -> "asyncio.Task | None":
    """Schedule the watchdog on the running event loop.

    Returns the asyncio.Task, or None if there is no running loop (so callers
    can decide whether to start it another way). Never raises — a failure to
    schedule must not break plugin registration.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        log.warning("[watchdog] no running event loop at start; watchdog not scheduled.")
        return None
    wd = Watchdog(
        circuit_breaker,
        provider_key=provider_key,
        endpoint=endpoint,
        interval_seconds=interval_seconds,
        consecutive_threshold=consecutive_threshold,
        probe_timeout_seconds=probe_timeout_seconds,
        probe=probe,
    )
    task = loop.create_task(wd.run())
    log.info("[watchdog] task scheduled on running event loop.")
    return task

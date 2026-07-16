"""
hermes_routing/watchdog.py — Self-healing proactive health watchdog (Phase 7 + v3.5).

A background asyncio task that probes the *primary cloud* endpoint on a fixed
interval and proactively forces the CircuitBreaker OPEN when the cloud is
unreachable (so Hermes Core's reactive fallback to the local llama-server at
127.0.0.1:8080 engages) and resets it to CLOSED when the cloud recovers.

This is strictly additive: it does not change any existing breaker transition.
It only *forces* OPEN (via CircuitBreaker.async_force_open, a Phase 7 addition)
or *resets* to CLOSED (via CircuitBreaker.async_reset) based on the watchdog's
own probe — a health signal independent of live-traffic failures recorded by the
adapter feedback hooks.

────────────────────────────────────────────────────────────────────────────
v3.5 — Thread-based persistent loop (the fix for the v3.4 "no running event
loop" bug)
────────────────────────────────────────────────────────────────────────────
v3.4 scheduled the watchdog on *Hermes's* runtime event loop, but on this host
Hermes Core invokes the plugin middleware from a *synchronous, loop-less*
context. ``asyncio.get_running_loop()`` therefore raised every time, so the
task was never bound and the watchdog never ran.

v3.5 fixes this by giving the watchdog its OWN dedicated background
``threading.Thread`` that runs a persistent ``asyncio`` event loop for the
lifetime of the process. This:

  * does not require any running loop in the host — it creates one,
  * never blocks the host (it is a separate OS thread),
  * owns the watchdog's coroutines on a single stable loop, so the
    CircuitBreaker's ``asyncio.Lock`` (which must always be bound to exactly
    ONE loop) is never split across loops,
  * supports a clean ``stop()`` that cancels the loop and joins the thread.

The ``WatchdogThread`` is the recommended entry point. The legacy
``start_watchdog()`` / ``Watchdog`` API is retained for backwards-compatible
tests and callers.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import yaml

from .circuit_breaker import LoopOwner, SyncCircuitBreaker

log = logging.getLogger("hermes.routing.watchdog")

# ── Endpoint resolution (v3.4) ───────────────────────────────────────────────
# Historically the watchdog hardcoded its probe to http://localhost:20128/v1.
# That made it impossible to trip the breaker by repointing Hermes's *configured*
# primary endpoint (model.base_url in config.yaml) to a dead port during an
# outage simulation. v3.4 makes the watchdog probe the *configured* primary
# endpoint instead, so an outage at the configured base_url is detected.
#
# Resolution order (highest precedence first):
#   1. HERMES_ROUTING_WATCHDOG_ENDPOINT  — explicit override (preserves prior API).
#   2. The active Hermes config.yaml ``model.base_url`` (the real primary the
#      operator manages). /models is appended if the value is a bare base_url.
#   3. DEFAULT_ENDPOINT  — legacy hardcoded fallback (backward compatibility).
DEFAULT_ENDPOINT = "http://localhost:20128/v1/models"
DEFAULT_PROVIDER_KEY = "hermes"  # the live primary provider in the plugin namespace
DEFAULT_INTERVAL_SECONDS = 60.0
DEFAULT_CONSECUTIVE_THRESHOLD = 3
DEFAULT_PROBE_TIMEOUT_SECONDS = 5.0


def _resolve_hermes_config_path() -> Path | None:
    """Locate the active Hermes config.yaml.

    Order: HERMES_ROUTING_HERMES_CONFIG -> HERMES_CONFIG_PATH -> HERMES_HOME/config.yaml
    -> ~/.hermes/config.yaml. Returns None if none exist.
    """
    for env in ("HERMES_ROUTING_HERMES_CONFIG", "HERMES_CONFIG_PATH"):
        p = os.environ.get(env)
        if p and Path(p).is_file():
            return Path(p)
    home = os.environ.get("HERMES_HOME")
    if home:
        p = Path(home) / "config.yaml"
        if p.is_file():
            return p
    p = Path.home() / ".hermes" / "config.yaml"
    if p.is_file():
        return p
    return None


def resolve_primary_endpoint() -> str:
    """Resolve the watchdog's probe endpoint from the configured primary.

    Returns the explicit override, else the active Hermes config.yaml
    ``model.base_url`` + ``/models`` suffix, else ``DEFAULT_ENDPOINT``.
    """
    override = os.environ.get("HERMES_ROUTING_WATCHDOG_ENDPOINT")
    if override:
        log.info(f"[watchdog] endpoint override via HERMES_ROUTING_WATCHDOG_ENDPOINT={override}")
        return override

    cfg_path = _resolve_hermes_config_path()
    if cfg_path is not None:
        try:
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            base = data.get("model", {}).get("base_url") if isinstance(data.get("model"), dict) else None
            if not base and isinstance(data.get("model"), str):
                # tolerate model: "provider" scalar form — no base_url there
                base = None
            if base:
                base = str(base).rstrip("/")
                endpoint = base if base.endswith("/models") else f"{base}/models"
                log.info(f"[watchdog] endpoint from {cfg_path.name} model.base_url -> {endpoint}")
                return endpoint
        except Exception as exc:  # never let config errors break watchdog setup
            log.warning(f"[watchdog] failed to read model.base_url from {cfg_path}: {exc!r}")

    log.info(f"[watchdog] endpoint fallback to DEFAULT_ENDPOINT={DEFAULT_ENDPOINT}")
    return DEFAULT_ENDPOINT


async def _default_probe(
    endpoint: str, timeout: float, client: httpx.AsyncClient | None = None
) -> bool:
    """Return True iff the endpoint returns HTTP 200.

    v3.7.1: the probe relies ONLY on the HTTP status code. It deliberately
    does NOT parse the response body or inspect any JSON keys — a malformed
    or schema-drifting body must never be mistaken for an outage. Any other
    outcome (non-200 status, network error, timeout, invalid URL) is a probe
    failure, and the exact exception is logged as WARNING so a genuine failure
    mode is visible in the logs instead of being silently swallowed.
    """
    own_client = client is None
    cl = client or httpx.AsyncClient(timeout=timeout)
    try:
        resp = await cl.get(endpoint)
        # Status-code-only check. No body parsing, no key inspection.
        if resp.status_code == 200:
            return True
        log.warning(
            f"[watchdog] probe to {endpoint} returned non-200 status "
            f"({resp.status_code}); treating as failure."
        )
        return False
    except Exception as exc:  # network error / timeout / invalid URL
        log.warning(f"[watchdog] probe to {endpoint} failed with exception: {exc!r}")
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

    # ── v3.5 helpers used by the thread runner ──────────────────────────────
    def run_on_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Drive ``self.run()`` on an externally-owned persistent loop.

        The owning ``WatchdogThread`` creates the loop and calls this; we set
        the stop event on loop shutdown so ``run()`` exits cleanly.
        """
        try:
            loop.run_until_complete(self.run())
        finally:
            # Ensure run()'s pending awaits unwind if cancelled.
            pass


def start_watchdog(
    circuit_breaker: Any,
    provider_key: str = DEFAULT_PROVIDER_KEY,
    endpoint: str | None = None,
    interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
    consecutive_threshold: int = DEFAULT_CONSECUTIVE_THRESHOLD,
    probe_timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    probe: Callable[[], Awaitable[bool]] | None = None,
) -> "asyncio.Task | None":
    """Schedule the watchdog on the running event loop (legacy v3.4 API).

    Returns the asyncio.Task if a loop is running, else None. Retained for
    backwards-compatible tests; new code should use ``WatchdogThread``.
    """
    if endpoint is None:
        endpoint = resolve_primary_endpoint()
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


# ── v3.5: thread-based runner (the fix) ──────────────────────────────────────
class WatchdogThread:
    """Run the self-healing watchdog in a dedicated background thread with its
    own persistent asyncio event loop.

    Why a thread + own loop (and not Hermes's loop):
      * Hermes Core invokes the plugin middleware from a synchronous,
        loop-less context on this host, so binding to its loop is impossible
        (v3.4 bug: "no running event loop at start").
      * A standalone thread with its own ``asyncio`` loop starts reliably from
        *any* context (``register()`` at import/sync time, or the first
        middleware call) and never blocks the host.
      * The watchdog coroutines run on exactly ONE stable loop for the process
        lifetime, which keeps the CircuitBreaker's ``asyncio.Lock`` correctly
        bound (no cross-loop ``RuntimeError``).

    Usage::

        wd = WatchdogThread(circuit_breaker, provider_key="hermes")
        wd.start()   # non-blocking; spins up the thread + loop
        ...
        wd.stop()    # sets the stop event, cancels the loop, joins the thread
    """

    def __init__(
        self,
        circuit_breaker: Any,
        provider_key: str = DEFAULT_PROVIDER_KEY,
        endpoint: str | None = None,
        interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
        consecutive_threshold: int = DEFAULT_CONSECUTIVE_THRESHOLD,
        probe_timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
        probe: Callable[[], Awaitable[bool]] | None = None,
        thread_name: str = "hermes-routing-watchdog",
    ) -> None:
        self._cb = circuit_breaker
        self._provider_key = provider_key
        self._endpoint = endpoint if endpoint is not None else resolve_primary_endpoint()
        self._interval = interval_seconds
        self._threshold = consecutive_threshold
        self._probe_timeout = probe_timeout_seconds
        self._probe = probe
        self._thread_name = thread_name
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._watchdog: Watchdog | None = None
        self._started = threading.Event()
        self._stop_requested = threading.Event()
        self._lock = threading.Lock()

    # ── Public control surface ──────────────────────────────────────────────
    def start(self) -> bool:
        """Start the watchdog thread. Idempotent + best-effort.

        Returns True if the thread is (now) running, False if it could not
        start (non-fatal — the plugin keeps working without self-healing).
        """
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True  # already running
            self._stop_requested.clear()
            self._thread = threading.Thread(
                target=self._thread_main, name=self._thread_name, daemon=True
            )
            self._thread.start()
            # Wait briefly for the loop to come up so callers can rely on the
            # watchdog being live immediately after start() returns.
            self._started.wait(timeout=5.0)
            return self._thread.is_alive()

    def stop(self, timeout: float = 10.0) -> None:
        """Request shutdown and join the watchdog thread.

        The watchdog runs a plain synchronous loop that sleeps on
        ``self._stop_requested`` (see ``_thread_main``), so stopping is just
        signalling the event and joining — there is no event loop to cancel.
        """
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._started.clear()
                return
            self._stop_requested.set()
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                log.warning("[watchdog] thread did not exit within timeout; leaving daemon.")
            self._thread = None
            self._started.clear()

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def endpoint(self) -> str:
        return self._endpoint

    # ── Internals ───────────────────────────────────────────────────────────
    def _thread_main(self) -> None:
        """Entry point of the background thread.

        v3.5 deadlock fix: this thread owns NO event loop of its own. It runs a
        plain synchronous loop and funnels EVERY CircuitBreaker access through
        ``SyncCircuitBreaker`` (which submits coroutines to the singleton
        ``LoopOwner`` loop via ``asyncio.run_coroutine_threadsafe``). Because the
        breaker's ``asyncio.Lock`` is therefore bound to exactly ONE loop — the
        LoopOwner loop — for the whole process, the cross-loop ``RuntimeError`` /
        deadlock that the old "own loop" design caused is eliminated.

        The probe coroutine is executed on the same LoopOwner loop (via
        ``LoopOwner.instance().run``) so a single loop hosts both the probe and
        all breaker mutations.
        """
        owner = LoopOwner.instance()
        sync = SyncCircuitBreaker(self._cb)
        consecutive_failures = 0
        consecutive_successes = 0
        self._started.set()
        log.info(
            f"[watchdog] thread started (tid={threading.get_ident()}): "
            f"endpoint={self._endpoint} interval={self._interval}s "
            f"(no own loop; routes through LoopOwner)"
        )
        try:
            while not self._stop_requested.is_set():
                # Probe on the shared LoopOwner loop (never the watchdog's own
                # loop, because there isn't one).
                try:
                    ok = bool(owner.run(self._probe()))
                except Exception as exc:  # network error / timeout / invalid URL
                    log.debug(f"[watchdog] probe to {self._endpoint} failed: {exc!r}")
                    ok = False

                if ok:
                    consecutive_successes += 1
                    consecutive_failures = 0
                else:
                    consecutive_failures += 1
                    consecutive_successes = 0

                try:
                    state = sync.get_state(self._provider_key).state.value
                except Exception as exc:
                    log.warning(f"[watchdog] could not read breaker state: {exc!r}")
                    state = None

                try:
                    if (
                        consecutive_failures >= self._threshold
                        and state is not None
                        and state != "open"
                    ):
                        sync.force_open(
                            self._provider_key,
                            reason=f"watchdog: {consecutive_failures} consecutive probe failures",
                        )
                        log.warning(
                            f"[watchdog] forced CircuitBreaker OPEN for "
                            f"'{self._provider_key}' after {consecutive_failures} "
                            f"probe failures."
                        )
                    elif (
                        consecutive_successes >= self._threshold
                        and state is not None
                        and state != "closed"
                    ):
                        sync.reset(self._provider_key)
                        log.info(
                            f"[watchdog] reset CircuitBreaker to CLOSED for "
                            f"'{self._provider_key}' after {consecutive_successes} "
                            f"probe successes."
                        )
                except Exception as exc:  # never let a breaker op break the loop
                    log.warning(f"[watchdog] breaker op failed: {exc!r}")

                # Interruptible sleep: returns as soon as stop() is requested.
                self._stop_requested.wait(timeout=self._interval)
        except Exception as exc:  # never let a crash in the thread go silent
            log.error(f"[watchdog] thread_main crashed: {exc!r}", exc_info=True)
        finally:
            self._started.clear()

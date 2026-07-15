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
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import yaml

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
    endpoint: str | None = None,
    interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
    consecutive_threshold: int = DEFAULT_CONSECUTIVE_THRESHOLD,
    probe_timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    probe: Callable[[], Awaitable[bool]] | None = None,
) -> "asyncio.Task | None":
    """Schedule the watchdog on the running event loop.

    ``endpoint`` defaults to ``None``, which means "resolve the configured
    primary endpoint" (v3.4): explicit override -> active Hermes config.yaml
    ``model.base_url`` -> ``DEFAULT_ENDPOINT`` fallback. Pass a literal string
    (e.g. ``DEFAULT_ENDPOINT``) to force the legacy behaviour.

    Returns the asyncio.Task, or None if there is no running loop (so callers
    can decide whether to start it another way). Never raises — a failure to
    schedule must not break plugin registration.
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

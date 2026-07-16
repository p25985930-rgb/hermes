"""
hermes_routing/circuit_breaker.py — Async circuit breaker with SQLite persistence.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from .models import CircuitBreakerConfig, CircuitState, ProviderHealth

T = TypeVar("T")

log = logging.getLogger("hermes.routing.circuit_breaker")


@dataclass
class CircuitBreakerState:
    """Persisted circuit breaker state."""
    provider: str
    state: CircuitState = CircuitState.CLOSED
    failures: int = 0
    successes: int = 0
    last_failure: float | None = None
    last_success: float | None = None
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    half_open_probes: int = 0
    updated_at: float = 0.0
    # ── Sliding-window dimension (V2.1, additive; coexists with count-based
    # evaluation so we neither replace nor duplicate existing behaviour) ──
    # Rolling 60s failure events: list of epoch-seconds timestamps. Trimmed to
    # the window on every read so it cannot grow unbounded.
    window_failures: list[float] = field(default_factory=list)
    window_successes: list[float] = field(default_factory=list)


class CircuitBreaker:
    """
    Async circuit breaker with SQLite persistence.

    States: CLOSED (normal) -> OPEN (failing) -> HALF_OPEN (testing) -> CLOSED

    Locking discipline to avoid deadlock:
      * Public async methods acquire `self._lock` exactly once, then call the
        private ``_`` helpers (which are lockless) — never the reverse. This
        prevents the classic asyncio.Lock reentrancy deadlock where a method
        that already holds the lock calls another method that tries to acquire
        the same non-reentrant lock.
      * Read-only helpers (`async_get_health`, `async_get_state`,
        `async_can_execute`) take the lock themselves and call only lockless
        private helpers.
    """

    def __init__(self, config: CircuitBreakerConfig, db_path: str = "circuit_breaker.db"):
        self.config = config
        self.db_path = db_path
        self._states: dict[str, CircuitBreakerState] = {}
        self._lock = asyncio.Lock()
        self._init_db()

    def _init_db(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS circuit_breakers (
                    provider TEXT PRIMARY KEY,
                    state TEXT NOT NULL,
                    failures INTEGER DEFAULT 0,
                    successes INTEGER DEFAULT 0,
                    last_failure REAL,
                    last_success REAL,
                    consecutive_failures INTEGER DEFAULT 0,
                    consecutive_successes INTEGER DEFAULT 0,
                    half_open_probes INTEGER DEFAULT 0,
                    updated_at REAL NOT NULL,
                    window_failures TEXT DEFAULT '[]',
                    window_successes TEXT DEFAULT '[]'
                )
            """)
            # V2.1: add the sliding-window columns to an existing DB without
            # dropping data (no-op on a fresh schema). Idempotent.
            for col in ("window_failures", "window_successes"):
                try:
                    conn.execute(
                        f"ALTER TABLE circuit_breakers ADD COLUMN {col} TEXT DEFAULT '[]'"
                    )
                except sqlite3.OperationalError:
                    # column already exists
                    pass

    def _load_state(self, provider: str) -> CircuitBreakerState:
        """Load state from database (synchronous, runs in executor)."""
        with sqlite3.connect(self.db_path) as conn:
            # Explicit columns (not SELECT *) so adding window columns does not
            # shift positional indices and break unpacking.
            row = conn.execute(
                """
                SELECT provider, state, failures, successes, last_failure,
                       last_success, consecutive_failures, consecutive_successes,
                       half_open_probes, updated_at,
                       COALESCE(window_failures, '[]'), COALESCE(window_successes, '[]')
                FROM circuit_breakers WHERE provider = ?
                """,
                (provider,),
            ).fetchone()
            if row:
                import json as _json
                return CircuitBreakerState(
                    provider=row[0],
                    state=CircuitState(row[1]),
                    failures=row[2],
                    successes=row[3],
                    last_failure=row[4],
                    last_success=row[5],
                    consecutive_failures=row[6],
                    consecutive_successes=row[7],
                    half_open_probes=row[8],
                    updated_at=row[9],
                    window_failures=_json.loads(row[10]) if row[10] else [],
                    window_successes=_json.loads(row[11]) if row[11] else [],
                )
            return CircuitBreakerState(provider=provider)

    async def _load_state_async(self, provider: str) -> CircuitBreakerState:
        """Load state from DB off the event loop."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._load_state, provider)

    def _save_state(self, state: CircuitBreakerState) -> None:
        """Save state to database (synchronous, runs in executor)."""
        import json as _json
        state.updated_at = time.time()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO circuit_breakers (
                    provider, state, failures, successes, last_failure,
                    last_success, consecutive_failures, consecutive_successes,
                    half_open_probes, updated_at,
                    window_failures, window_successes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider) DO UPDATE SET
                    state=excluded.state,
                    failures=excluded.failures,
                    successes=excluded.successes,
                    last_failure=excluded.last_failure,
                    last_success=excluded.last_success,
                    consecutive_failures=excluded.consecutive_failures,
                    consecutive_successes=excluded.consecutive_successes,
                    half_open_probes=excluded.half_open_probes,
                    updated_at=excluded.updated_at,
                    window_failures=excluded.window_failures,
                    window_successes=excluded.window_successes
            """, (
                state.provider, state.state.value, state.failures, state.successes,
                state.last_failure, state.last_success, state.consecutive_failures,
                state.consecutive_successes, state.half_open_probes, state.updated_at,
                _json.dumps(state.window_failures), _json.dumps(state.window_successes),
            ))

    async def _save_state_async(self, state: CircuitBreakerState) -> None:
        """Save state to DB off the event loop."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._save_state, state)

    # ── Private lockless state accessors (callers hold self._lock) ────────────

    def _get_cached_state(self, provider: str) -> CircuitBreakerState:
        """Return cached state, loading it lazily. Lockless — caller holds lock."""
        if provider not in self._states:
            self._states[provider] = self._load_state(provider)
        return self._states[provider]

    # ── Public read-only methods (acquire lock once) ──────────────────────────

    async def async_get_health(self, provider: str) -> ProviderHealth:
        """Get provider health from circuit breaker state."""
        async with self._lock:
            state = self._get_cached_state(provider)
            return ProviderHealth(
                provider=provider,
                state=state.state,
                failures=state.failures,
                successes=state.successes,
                last_failure=state.last_failure,
                last_success=state.last_success,
                consecutive_failures=state.consecutive_failures,
                consecutive_successes=state.consecutive_successes,
                last_error=None,
                half_open_probes=state.half_open_probes,
            )

    async def async_get_state(self, provider: str) -> CircuitBreakerState:
        """Get full circuit breaker state."""
        async with self._lock:
            return self._get_cached_state(provider)

    # ── Sliding-window helpers (V2.1, additive) ──────────────────────────────
    # These maintain a rolling timestamp log of recent success/failure events
    # per provider. The count-based state machine above remains the primary
    # gate; the window is a *secondary* gate that can additionally trip a
    # CLOSED breaker to OPEN when the recent failure rate is high, even if the
    # consecutive-failure count has not yet crossed its threshold. They coexist.

    def _trim_window(self, state: CircuitBreakerState, now: float) -> None:
        """Drop events older than window_seconds (lockless; caller holds lock)."""
        window = self.config.window_seconds
        if not window or window <= 0:
            return
        cutoff = now - window
        state.window_failures = [t for t in state.window_failures if t >= cutoff]
        state.window_successes = [t for t in state.window_successes if t >= cutoff]

    def _window_should_open(self, state: CircuitBreakerState, now: float) -> tuple[bool, str]:
        """Return (should_open, reason) from the rolling window (lockless)."""
        cfg = self.config
        if not cfg.window_seconds or cfg.window_seconds <= 0:
            return False, ""  # window dimension disabled -> never trips on its own
        self._trim_window(state, now)
        total = len(state.window_failures) + len(state.window_successes)
        if total < cfg.window_min_calls:
            return False, ""  # not enough samples; defer to count-based logic
        rate = len(state.window_failures) / total if total else 0.0
        if rate >= cfg.window_failure_rate:
            return True, (
                f"window open (failure_rate {rate:.2f} >= "
                f"{cfg.window_failure_rate:.2f} over {total} calls in "
                f"{cfg.window_seconds:.0f}s)"
            )
        return False, ""

    def _record_window(self, state: CircuitBreakerState, success: bool, now: float) -> None:
        """Append an event to the rolling window (lockless; caller holds lock)."""
        if not self.config.window_seconds or self.config.window_seconds <= 0:
            return
        if success:
            state.window_successes.append(now)
        else:
            state.window_failures.append(now)
        self._trim_window(state, now)

    async def async_can_execute(self, provider: str) -> tuple[bool, str]:
        """
        Check if request can execute.
        Returns (allowed, reason).
        """
        async with self._lock:
            state = self._get_cached_state(provider)
            now = time.time()

            if state.state == CircuitState.CLOSED:
                # V2.1 (additive): the rolling-window gate can *additionally*
                # trip OPEN even when the consecutive-failure count is below its
                # threshold. If the window says open, we persist the state so
                # subsequent decisions agree. The count-based path is untouched.
                should_open, win_reason = self._window_should_open(state, now)
                if should_open:
                    state.state = CircuitState.OPEN
                    state.last_failure = state.last_failure or now
                    await self._save_state_async(state)
                    log.warning(f"Circuit breaker {provider}: CLOSED -> OPEN ({win_reason})")
                    return False, win_reason
                return True, "closed"

            if state.state == CircuitState.OPEN:
                # Check if timeout has passed to transition to HALF_OPEN
                if state.last_failure and (now - state.last_failure) >= self.config.timeout_seconds:
                    state.state = CircuitState.HALF_OPEN
                    state.half_open_probes = 0
                    await self._save_state_async(state)
                    log.info(f"Circuit breaker {provider}: OPEN -> HALF_OPEN")
                    return True, "half_open"
                return False, f"open (retry after {self.config.timeout_seconds - (now - (state.last_failure or 0)):.0f}s)"

            if state.state == CircuitState.HALF_OPEN:
                if state.half_open_probes < self.config.half_open_max_calls:
                    return True, "half_open"
                return False, "half_open_max_probes"

            return False, "unknown_state"

    # ── Public mutating methods (acquire lock once; call lockless helpers) ─────

    async def async_record_success(self, provider: str) -> None:
        """Record a successful call."""
        async with self._lock:
            state = self._get_cached_state(provider)
            state.successes += 1
            state.consecutive_successes += 1
            state.consecutive_failures = 0
            state.last_success = time.time()

            if state.state == CircuitState.HALF_OPEN:
                if state.consecutive_successes >= self.config.success_threshold:
                    state.state = CircuitState.CLOSED
                    state.consecutive_failures = 0
                    state.consecutive_successes = 0
                    state.half_open_probes = 0
                    log.info(f"Circuit breaker {provider}: HALF_OPEN -> CLOSED")
                else:
                    state.half_open_probes += 1

            # V2.1 (additive): record the rolling-window event.
            self._record_window(state, True, time.time())
            await self._save_state_async(state)

    async def async_record_failure(self, provider: str, error: str) -> None:
        """Record a failed call."""
        async with self._lock:
            state = self._get_cached_state(provider)
            state.failures += 1
            state.consecutive_failures += 1
            state.consecutive_successes = 0
            state.last_failure = time.time()

            if state.state == CircuitState.HALF_OPEN:
                state.state = CircuitState.OPEN
                state.half_open_probes = 0
                log.warning(f"Circuit breaker {provider}: HALF_OPEN -> OPEN (failure in probe)")
            elif state.state == CircuitState.CLOSED:
                if state.consecutive_failures >= self.config.failure_threshold:
                    state.state = CircuitState.OPEN
                    log.warning(f"Circuit breaker {provider}: CLOSED -> OPEN ({state.consecutive_failures} consecutive failures)")

            # V2.1 (additive): record the rolling-window event.
            self._record_window(state, False, time.time())
            await self._save_state_async(state)

    async def async_reset(self, provider: str) -> None:
        """Manually reset circuit breaker to CLOSED."""
        async with self._lock:
            state = self._get_cached_state(provider)
            state.state = CircuitState.CLOSED
            state.consecutive_failures = 0
            state.consecutive_successes = 0
            state.half_open_probes = 0
            await self._save_state_async(state)
            log.info(f"Circuit breaker {provider}: MANUALLY RESET -> CLOSED")

    async def async_force_open(self, provider: str, reason: str = "watchdog forced open") -> None:
        """Proactively force the breaker OPEN regardless of live-traffic counts.

        Phase 7 (v2.3): used by the health watchdog to trip the breaker when the
        primary cloud endpoint is unreachable, so Hermes Core's reactive fallback
        to the local llama-server engages. Additive — does not alter the existing
        count-based/half-open transitions; it only *forces* OPEN.
        """
        async with self._lock:
            state = self._get_cached_state(provider)
            state.state = CircuitState.OPEN
            state.last_failure = state.last_failure or time.time()
            state.consecutive_failures = max(state.consecutive_failures, 1)
            await self._save_state_async(state)
            log.warning(f"Circuit breaker {provider}: WATCHDOG FORCED OPEN ({reason})")

    async def async_get_all_states(self) -> dict[str, CircuitBreakerState]:
        """Get all circuit breaker states (snapshot; not cached under lock)."""

        def _load_all() -> dict[str, CircuitBreakerState]:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute("SELECT * FROM circuit_breakers").fetchall()
                return {
                    row[0]: CircuitBreakerState(
                        provider=row[0],
                        state=CircuitState(row[1]),
                        failures=row[2],
                        successes=row[3],
                        last_failure=row[4],
                        last_success=row[5],
                        consecutive_failures=row[6],
                        consecutive_successes=row[7],
                        half_open_probes=row[8],
                        updated_at=row[9],
                    )
                    for row in rows
                }

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _load_all)

    async def restore_startup_state(self) -> dict[str, CircuitBreakerState]:
        """Eagerly restore persisted breaker state from the DB at startup.

        Phase 19 (v4.1.0) hardening: previously a freshly-instantiated
        ``CircuitBreaker`` only lazily loaded a provider's state on its *first*
        ``async_can_execute`` / ``async_get_state`` call. That lazy path had a
        flaw: an OPEN provider whose ``last_failure`` was already older than
        ``timeout_seconds`` would be flipped straight to HALF_OPEN on the first
        post-restart check, so a provider that was OPEN before a restart did NOT
        reliably *stay* OPEN after it.

        This method loads every persisted row into ``self._states`` up front and,
        for each OPEN provider, *refreshes* ``last_failure`` to "now" (and
        persists it) so the half-open timeout countdown restarts from process
        start. A provider that was OPEN before the restart therefore remains OPEN
        for the full ``timeout_seconds`` window after the restart — exactly the
        behaviour the directive requires. Idempotent: safe to call once at
        registration / plugin init.

        Returns the restored in-memory state map.
        """
        loop = asyncio.get_event_loop()
        restored = await loop.run_in_executor(None, self._restore_startup_state_sync)
        return restored

    def _restore_startup_state_sync(self) -> dict[str, CircuitBreakerState]:
        """Synchronous body of ``restore_startup_state`` (runs in executor)."""
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT provider, state, failures, successes, last_failure,
                       last_success, consecutive_failures, consecutive_successes,
                       half_open_probes, updated_at,
                       COALESCE(window_failures, '[]'), COALESCE(window_successes, '[]')
                FROM circuit_breakers
                """
            ).fetchall()

        import json as _json

        restored: dict[str, CircuitBreakerState] = {}
        for row in rows:
            state = CircuitBreakerState(
                provider=row[0],
                state=CircuitState(row[1]),
                failures=row[2],
                successes=row[3],
                last_failure=row[4],
                last_success=row[5],
                consecutive_failures=row[6],
                consecutive_successes=row[7],
                half_open_probes=row[8],
                updated_at=row[9],
                window_failures=_json.loads(row[10]) if row[10] else [],
                window_successes=_json.loads(row[11]) if row[11] else [],
            )
            # OPEN providers get their timeout clock reset to process start so
            # they genuinely stay OPEN after a restart (instead of immediately
            # half-opening on the first check).
            if state.state == CircuitState.OPEN:
                state.last_failure = now
                self._save_state(state)
            restored[state.provider] = state

        # Mirror into the in-memory cache so lazy accessors see the restored
        # state immediately (no re-read from DB needed).
        self._states.update(restored)
        log.info(
            "CircuitBreaker restored %d persisted state(s) from %s "
            "(OPEN=%d).",
            len(restored),
            self.db_path,
            sum(1 for s in restored.values() if s.state == CircuitState.OPEN),
        )
        return restored

    async def close(self) -> None:
        """Close any open connections."""
        pass


# ── v3.5: single shared loop owner ────────────────────────────────────────────
# The CircuitBreaker's asyncio.Lock must ALWAYS be bound to exactly ONE event
# loop. On this host Hermes Core drives the plugin middleware from a
# synchronous, loop-less context, and the v3.5 watchdog runs on its own
# background thread/loop. If different callers each created their own loop, the
# lock would be rebound across loops and raise "bound to a different loop"
# RuntimeErrors. A single persistent LoopOwner (one daemon thread, one loop)
# that EVERY synchronous breaker access submits to eliminates that hazard: the
# lock is bound once, to the owner loop, for the whole process.
class LoopOwner:
    """Owns one persistent asyncio event loop on a background daemon thread.

    Synchronous callers (the plugin adapter's feedback hooks, the v3.5
    watchdog) submit coroutines via ``run(coro)``; the coroutine executes on
    the owner loop and its result (or exception) is returned to the caller
    thread. This is the canonical "drive an event loop from another thread"
    pattern (``call_soon_threadsafe`` + a ``Future``), not ``run_until_complete``
    from a foreign thread (which would conflict with the running loop).
    """

    _instance: "LoopOwner | None" = None
    _instance_lock = threading.Lock()
    _shutdown = False

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._started = threading.Event()
        self._start_lock = threading.Lock()

    @classmethod
    def instance(cls) -> "LoopOwner":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def ensure_started(self) -> None:
        """Start the owner thread/loop if not already running (idempotent)."""
        if self._shutdown:
            return
        with self._start_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._thread_main,
                name="hermes-routing-loopowner",
                daemon=True,
            )
            self._thread.start()
            self._started.wait(timeout=5.0)

    def _thread_main(self) -> None:
        try:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._started.set()
            self._loop.run_forever()
        except Exception as exc:  # pragma: no cover - defensive
            log.error(f"LoopOwner loop crashed: {exc!r}", exc_info=True)
        finally:
            if self._loop is not None and not self._loop.is_closed():
                self._loop.close()
            self._loop = None

    def run(self, coro: Any) -> Any:
        """Submit ``coro`` to the owner loop and return its result (blocking)."""
        self.ensure_started()
        if self._loop is None or self._loop.is_closed():
            raise RuntimeError("LoopOwner loop is not available")
        fut: "concurrent.futures.Future[Any]" = concurrent.futures.Future()

        def _on_done(task: asyncio.Future) -> None:
            if task.exception() is not None:
                fut.set_exception(task.exception())
            else:
                fut.set_result(task.result())

        def _submit() -> None:
            task = self._loop.create_task(coro)
            task.add_done_callback(_on_done)

        self._loop.call_soon_threadsafe(_submit)
        return fut.result()

    def call_soon(self, fn: Callable[[], None]) -> None:
        """Schedule ``fn`` to run on the owner loop (fire-and-forget)."""
        self.ensure_started()
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(fn)

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the owner loop and join its thread (best-effort)."""
        LoopOwner._shutdown = True
        loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None


# Synchronous wrappers for convenience
class SyncCircuitBreaker:
    """Synchronous wrapper for non-async contexts.

    v3.5: all breaker access is funnelled through the single shared
    ``LoopOwner`` loop so the breaker's ``asyncio.Lock`` is bound to exactly
    one loop for the whole process (see ``LoopOwner``). This replaces the old
    per-call ``new_event_loop()`` behaviour that could split the lock across
    loops once the v3.5 watchdog began running on its own thread.
    """

    def __init__(self, circuit_breaker: CircuitBreaker):
        self._cb = circuit_breaker

    def _run(self, coro: Any) -> Any:
        return LoopOwner.instance().run(coro)

    def get_health(self, provider: str) -> ProviderHealth:
        return self._run(self._cb.async_get_health(provider))

    def can_execute(self, provider: str) -> tuple[bool, str]:
        return self._run(self._cb.async_can_execute(provider))

    def record_success(self, provider: str) -> None:
        self._run(self._cb.async_record_success(provider))

    def record_failure(self, provider: str, error: str) -> None:
        self._run(self._cb.async_record_failure(provider, error))

    def get_state(self, provider: str) -> CircuitBreakerState:
        return self._run(self._cb.async_get_state(provider))

    def reset(self, provider: str) -> None:
        self._run(self._cb.async_reset(provider))

    def force_open(self, provider: str, reason: str = "watchdog forced open") -> None:
        self._run(self._cb.async_force_open(provider, reason))

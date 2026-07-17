# ADR 001 — Watchdog & CircuitBreaker on a Dedicated Background Thread

- **Status:** Accepted
- **Date:** 2026-07-17
- **Deciders:** hermes_routing maintainers
- **Tags:** concurrency, asyncio, watchdog, circuit-breaker

## Context

The `hermes_routing` plugin is loaded by Hermes Core and driven from a
**synchronous, loop-less context** — the plugin middleware (`adapter.py`) runs
outside any asyncio event loop that Hermes owns.

Two subsystems need to run coroutines:

1. The **Watchdog** (`watchdog.py`) — a self-healing probe that periodically
   re-opens HALF_OPEN breakers and clears stale OPEN states.
2. The **CircuitBreaker** (`circuit_breaker.py`) — holds an `asyncio.Lock` that
   guards its state and persists to SQLite off the loop.

The CircuitBreaker's `asyncio.Lock` **must always be bound to exactly ONE event
loop** for the lifetime of the process. The problem: if different callers each
created (or reached) their own loop, the lock would be rebound across loops and
raise `"bound to a different loop"` `RuntimeError`s. Concretely, a feedback hook
running on a thread whose loop differs from the one that bound the breaker's lock
would fault and silently skip recording.

## Decision

We moved the Watchdog probe **and** all CircuitBreaker coroutine execution onto
a **single dedicated background thread** that owns one persistent asyncio event
loop — the `LoopOwner` (circuit_breaker.py:478).

- `LoopOwner` is a process-wide singleton (one daemon thread, one loop).
- Synchronous callers (the plugin adapter's feedback hooks, the watchdog) submit
  coroutines via `LoopOwner.instance().run(coro)`, which executes on the owner
  loop and returns the result (or exception) to the caller thread using the
  canonical `call_soon_threadsafe` + `Future` pattern.
- The watchdog runs as `threading.Thread` (watchdog.py:376) whose entry point
  submits its probe coroutine to the same `LoopOwner` loop via
  `asyncio.run_coroutine_threadsafe`. A single loop hosts both the probe and the
  breaker, so the lock is bound once, to the owner loop, for the whole process.

We deliberately do **not** use `run_until_complete` from a foreign thread
(that would conflict with the running loop) and do **not** let each caller spin
up its own loop.

## Consequences

**Positive**
- The classic asyncio cross-loop `RuntimeError` is eliminated: the lock is bound
  exactly once for the process.
- Synchronous Hermes middleware can safely drive async breaker/telemetry work
  without blocking Hermes's own (loop-less) thread.
- Watchdog probes and breaker mutations share one consistent loop context.

**Negative / trade-offs**
- One more long-lived daemon thread to manage (startup ordering + graceful
  shutdown must be handled; `LoopOwner.ensure_started()` is idempotent and
  `_shutdown` guards teardown).
- All breaker work serializes through a single loop; high-frequency synchronous
  callers wait on `Future` results. This is acceptable because breaker/telemetry
  I/O is offloaded to `run_in_executor` (ThreadPoolExecutor) and is not
  network-bound on the hot path.

## Confirmation (evidence)

- `circuit_breaker.py:469-477` — comment: "single shared loop owner … the lock is
  bound once, to the owner loop, for the whole process."
- `circuit_breaker.py:478` — `class LoopOwner` owns one persistent loop on a
  background daemon thread.
- `watchdog.py:317` — "Run the self-healing watchdog in a dedicated background
  thread"; `watchdog.py:376` — `self._thread = threading.Thread(...)`.

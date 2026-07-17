# Changelog

All notable changes to the `hermes_routing` plugin are documented here.
This project adheres to a versioned release cadence where each phase ships a
tagged, stable release. Entries are ordered newest-first.

The format is based on [Keep a Changelog](https://keepachangelog.com/).

---

## [5.1.0] — Local-First Hedging (feature-complete, tagged `v5.1.0-stable`)

- **Local-First Hedging** — when every cloud provider is rejected by its circuit
  breaker (OPEN), the routing oracle now relaxes the model constraint and falls
  back to a *local* route pool (e.g. an OpenVINO / Ollama endpoint) instead of
  force-failing. The request stays alive on the local endpoint. This is strictly
  within the plugin's authority: only the `model` string is rewritten, never the
  destination `base_url` / `api_key` (the security boundary owned by Hermes Core).
- Graceful degradation is now the default posture under total cloud outage.

## [5.0.0] — Graceful Degradation & Response Cache

- **Graceful Degradation** — expanded fail-open posture: a raised `decide()`
  returns `None` (passthrough, request untouched); feedback-hook errors are
  swallowed so telemetry/circuit-breaker faults can never break a user request.
- **Response Cache** (`cache.py`) — SQLite-backed caching of provider responses
  to short-circuit repeat calls and reduce spend under redundant traffic.
- Reworked telemetry persistence and provider-health surfacing.

## [4.x] — Hardening (v4.1.0 → v4.3.0 stable line)

- **Hardening** — concurrency hardening of the per-request decision map
  (`_decisions`, keyed by Hermes correlation id) with a TTL sweep + hard cap so
  orphaned entries cannot leak; id-bearing requests no longer touch the legacy
  `_last_decision` mirror (eliminates a residual cross-request clobber channel).
- Budget reconciliation (daily / monthly spend limits per route) enforced against
  telemetry.
- Static invariant audit (`scripts/audit_invariants.py`) + immunity test suite
  (`tests/test_immunity.py`) introduced as release gates.

## [3.6.0] — HedgeExecutor (feature/v3.6-hedge-executor)

- **HedgeExecutor** (`hedge.py`) — fire a parallel fallback request after a
  latency threshold and return the first to complete, replacing ad-hoc
  fallback chains with a structured executor.
- Watchdog (`watchdog.py`) self-healing probe runs on a dedicated background
  thread hosting a single persistent `LoopOwner` event loop (see
  `docs/adr/001-loopowner-thread-safety.md`).

## [3.5.0] — Circuit Breaker LoopOwner

- **LoopOwner** — a single shared persistent asyncio event loop on a background
  daemon thread. All synchronous circuit-breaker access submits to it, so the
  `asyncio.Lock` is bound exactly once for the whole process and the classic
  "bound to a different event loop" RuntimeError is eliminated.

## [3.0.0] — Safe Routing Enforcement

- **Capability-based safe routing** — the circuit breaker became the *authority*
  over which providers may be selected; OPEN breakers are skipped before scoring,
  so `decide()` never returns a dead endpoint.
- Routing rewrites only `request["model"]` and sets a transient
  `_routed_by_plugin` marker — endpoint selection (`base_url` / `api_key`)
  stays owned by Hermes Core (see `docs/adr/002-safe-routing-enforcement.md`).

## [2.x] — Brain Manager, Watchdog, Capability Routing (v2.0.0 → v2.3.0)

- **Capability Routing** — per-route policy selection (balanced / throughput /
  cost / quality / latency) across chat, code, reasoning, vision, tool_use.
- **Brain Manager** — provider/model capability registry driving policy scoring.
- **Watchdog** — self-healing probe that re-opens half-open breakers and clears
  stale OPEN states.

## [1.1.0] — Initial Capability Routing

- First feature release beyond the frozen v1.0.0 production baseline.
- Introduced the synchronous routing oracle (`Router.decide()`), the
  `SyncCircuitBreaker` worker-thread escape (ThreadPoolExecutor + per-thread
  `asyncio.new_event_loop()`), and the `adapter.py` integration seam.
- Fixed the middleware deadlock and the wheel packaging defects that blocked
  live provider calls.

---

### Version-tag legend

- `v1.0.0` — frozen production baseline (commit `69a653d` + controlled Phase
  2.2→3→3.1 adapter fixes).
- `v1.1.0` → `v5.1.0-stable` — the feature line documented above.
- `v5.1.1-docs` — documentation-only release (this changelog, ADRs, deploy guide).

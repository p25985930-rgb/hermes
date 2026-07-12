# Hermes Routing — Release Notes (v1.0.0, Production Baseline)

- **Version:** 1.0.0
- **Release date:** 2026-07-12
- **Status:** PRODUCTION-READY — frozen baseline established.
- **Commit establishing baseline:** `69a653d` (master) plus controlled Phase 2.2→3→3.1 fixes applied on top (adapter.py only).
- **Wheel:** `hermes_routing-1.0.0-py3-none-any.whl`
- **See also:** BASELINE.md, RUNTIME_INVARIANTS.md, MAINTENANCE.md, FUTURE_CHANGE_POLICY.md

---

## 1. Architecture

Hermes Routing is a plugin for Hermes Agent that intercepts LLM requests at a
single integration seam (`adapter.py`) and applies policy-based routing,
circuit breaking, hedging, telemetry, and budget enforcement across multiple
providers.

```
Layer 1 — Runtime (Layer 1, frozen)
  adapter.py          ← Hermes integration seam (host contract: register(ctx))
    │  llm_request_middleware()       routes the request
    │  post_api_request_hook()        credits success / records telemetry
    │  api_request_error_hook()       records failure / drives circuit breaker
    └─ per-request decision map (_decisions, keyed by correlation id)
  router.py           ← routing engine; Router.decide() = synchronous oracle
  provider_gateway.py ← only module that performs HTTP; provider error taxonomy
  circuit_breaker.py  ← per-provider OPEN/HALF_OPEN/CLOSED; SyncCircuitBreaker
  classifier.py       ← heuristic message → route classifier
  config.py          ← router.yaml loader (env expansion, hot reload)
  models.py          ← all dataclasses + model_dump() serialization
  telemetry.py       ← SQLite telemetry store
  contract.py        ← frozen public contract (DO NOT MODIFY)
  plugin.py          ← RouterPlugin entry point (hermes.plugins)

Layer 2 — Protection: invariants (DO_NOT_BREAK.md) + tests (test_immunity.py)
                             + static audit (audit_invariants.py)
Layer 3 — Observability: diagnostic_status / audit_report / audit_report.json
Layer 4 — Release: safety gate (safety_gate.sh) + wheel verification

Dependency direction is strictly downward (Layer N may observe N-1, never
depend upward). See DOCS/OPERATING_MODEL.md.
```

**Routing decision flow:** `llm_request_middleware` → `Router.decide()` (the
*synchronous* oracle — NOT `Router.route()`) → rewrite only `request["model"]`,
set a transient `_routed_by_plugin` marker → return the (otherwise unchanged)
request. Feedback hooks look up the saved decision via the request's
correlation id (`api_request_id` → `task_id` → `turn_id`) and credit the
correct provider to the circuit breaker / telemetry.

**Fail-open:** if `decide()` raises, the middleware logs and returns `None`
(passthrough, request untouched). If a feedback hook raises, it is swallowed so
a telemetry/circuit-breaker error can never break the user's request.

---

## 2. Completed Phases

- **Initial release (v1.0.0):** critical deadlock + packaging hotfixes; live
  provider-call blockers fixed (ProviderGatewayError import, nested-dataclass
  serialization, response model `message`/`model_dump`).
- **CI quality gate:** permanent offline-safe CI (ruff + mypy + pytest); robust
  production config path; self-aware live test.
- **Step 3 — Budget Reconciliation:** daily/monthly spend limits per route,
  enforced against telemetry.
- **Step 4 — Intention Classification:** heuristic message → route classifier
  with configurable rules.
- **Phase 2.2 — Concurrency Attribution Reproduction (read-only):** reproduced
  the `_last_decision` cross-request overwrite defect deterministically.
- **Phase 3 — Concurrency Fix:** replaced the single global slot with the
  per-request `_decisions` dict keyed by correlation id.
- **Phase 3.1 — Concurrency Hardening:** (a) bounded the decision map with a
  synchronous TTL sweep + hard cap so orphaned entries cannot leak; (b)
  stopped id-bearing requests from touching the legacy `_last_decision` mirror
  (mirror used only by genuinely id-less callers). Both changes are in
  `adapter.py` only; all other runtime behaviour preserved.

---

## 3. Major Defects Fixed

| Defect | Phase | Fix |
|--------|-------|-----|
| Middleware deadlock / async-blocking provider call in the request path | Initial | Rewritten to use `Router.decide()` sync oracle + `SyncCircuitBreaker` worker-thread escape (ThreadPoolExecutor + per-thread `asyncio.new_event_loop()`). |
| Packaging: wheel did not ship `router.yaml.example` / wrong entry points | Initial | `pyproject.toml` package-data + correct `hermes.plugins` / `hermes_agent.plugins` entry points. |
| Live provider calls raised on import/schema mismatch | Initial | Import `ProviderGatewayError`; serialize nested dataclasses via `model_dump()`; add `message` field. |
| `_last_decision` shared global corrupted circuit-breaker + budget feedback under concurrent requests (silent, 100% under forced interleave) | 2.2→3 | Per-request `_decisions` map keyed by Hermes correlation id. |
| Orphaned decision-map entries could grow without bound when a feedback hook never fired | 3.1 | Synchronous TTL sweep (`_DECISION_TTL_SECONDS=300`) + hard cap (`_DECISION_MAX_ENTRIES=4096`); companion `_decision_times` map kept in lock-step. |
| Id-bearing requests wrote the legacy `_last_decision` mirror (residual cross-request clobber channel) | 3.1 | Middleware branches on `correlation_id`: id present → write only `_decisions`; id absent → write only `_last_decision`. |

---

## 4. Remaining Accepted Risks (managed, out of scope)

1. **Legacy id-less mirror is non-thread-safe.** Two concurrent *id-less*
   requests can still mis-attribute. Accepted: the real Hermes runtime always
   supplies a correlation id and never reaches that branch. Documented in
   DOCS/phase3_1_hardening.md.
2. **`SyncCircuitBreaker._run` "bound to a different event loop"** fault when a
   feedback hook runs on a thread whose loop differs from the one that bound the
   breaker's `asyncio.Lock`. The feedback hooks already swallow/guard it, so the
   circuit-breaker may silently skip recording in that narrow case. Lives in
   `circuit_breaker.py` (frozen). Triaged, not fixed — separate defect.
3. **Decision map is a plain module global with no lock.** Individual
   `setitem`/`pop` are atomic under the CPython GIL and key isolation keeps
   concurrent id-bearing requests safe; no single-key race introduced.
4. **TTL (300 s)** assumes a feedback hook fires within that window. Normal
   hooks are ms-scale (6 orders of magnitude inside the window), so live
   in-flight work is never swept.
5. **Hedging / fallback chains** execute on the *original* request; the
   per-request decision map is keyed once (at middleware time) and not
   re-keyed, which is correct because the correlation id is stable for the
   request's lifetime.

---

## 5. Verification Status

All gates were run during Phase 3.1 hardening and remain the baseline evidence:

- `python -m py_compile` on every module — PASS.
- `python -c "import hermes_routing"` — PASS.
- `pytest -m "not network"` — **93 passed, 1 deselected** (full suite).
- `scripts/audit_invariants.py` (parser-aware static audit) — All static
  invariants OK.
- `tests/test_immunity.py` — **18 passed** (frozen-source failure boundaries).
- Wheel build + install (`--no-deps`) + entry-point verification — PASS.
- `tests/test_concurrency_attribution.py` — 16 passed (control + repro + 3.1
  regression).
- `tests/test_phase3_1_hardening.py` — 4 passed (incl. bounded-memory stress).

Authoritative live evidence files (Layer 3, read-only):
`DOCS/audit_report.md` and `DOCS/audit_report.json` (generated by
`scripts/audit_report.py`, which imports nothing from the runtime and mutates
no files).

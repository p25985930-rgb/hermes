# PHASE 2.2 — Concurrency Attribution Reproduction  &  PHASE 3 — Fix

**PHASE 2.2 (READ-ONLY):** reproduction only — no runtime file modified.
**PHASE 3 (FIX):** the reproduced defect is now fixed in `adapter.py` only.

**Question:** Can `_last_decision` feedback attribution be corrupted under
concurrent requests?

**PHASE 2.2 verdict:** **REPRODUCED (FAIL)** — a single module-level global
shared between the routing middleware and the feedback hooks, with no
per-request correlation or lock.

**PHASE 3 verdict:** **FIXED (PASS)** — the global `_last_decision` is replaced
by a per-request dict `_decisions` keyed on Hermes' correlation id
(`api_request_id` → `task_id` → `turn_id`, which Hermes passes to *both* the
middleware and the feedback hooks). The single global is retained as a
backward-compat mirror for id-less callers/tests.

---

## Shared mutable state

`hermes_routing/adapter.py`:

- `adapter._last_decision: dict | None = None` (module global, line 41)
- Written in `llm_request_middleware` (lines 198-204)
- Read then **cleared** in `_consume_decision` (lines 247-255), called by both
  `api_request_error_hook` (line 322) and `post_api_request_hook` (line 341)

Hermes does not thread the stashed decision dict through to the feedback
hooks (documented at adapter.py:38-41), so the adapter relies on a single
global slot per *process*. Under interleaving, request B overwrites A's slot.

## Exact reproduction sequence (PHASE 2.2)

```
1. A enters llm_request_middleware  -> _last_decision = {provider: alpha, ...}
2. B enters llm_request_middleware  -> _last_decision = {provider: beta,  ...}  # OVERWRITE
3. A's post_api_request_hook runs   -> _consume_decision() reads beta, clears stash
4. B's post_api_request_hook runs   -> stash is None -> provider falls back to "hermes"
```

## Expected vs Actual (observed in run)

| Outcome | Expected | Actual (corrupted) |
|---|---|---|
| Success of request A | credited to `alpha` (+1 success, +0 hermes) | credited to `beta` (+1 beta, +0 alpha) |
| Success of request B | credited to `beta` (+1 beta) | credited to `hermes` (+1 hermes, +0 beta) |
| `_last_decision` | per-request, not overwritten | overwritten by B before A's hook |
| Circuit-breaker counters | alpha=1, beta=1, hermes=0 | alpha=0, beta=1, hermes=1 |
| Budget reconciliation route | A→"code", B→"chat" | A→B's route, B→default "chat" |
| Exceptions | none | none (silent corruption) |

The corruption is **silent** — no exception is raised; the circuit breaker and
budget reconciliation simply record outcomes against the wrong provider. This
means a healthy `alpha` can be penalized for `beta`'s failures (or vice-versa),
and the live `hermes` provider can accumulate phantom successes/failures that
distort future routing.

## Reproduction status

- **Deterministic:** yes. Both a single-threaded interleave (faithful to the
  real Hermes event-loop callback ordering) and a barrier-forced threaded
  harness reproduce the interleaving on every run.
- **Stress rate:** 40/40 (100%) of forced-interleave runs corrupted.
- **Control:** run sequentially (each request fully completes before the next),
  attribution is correct — confirming the bug requires *interleaving*, not the
  per-request logic itself.
- **Evidence captured by:** `test_concurrency_attribution.py` (control PASSES;
  4 repro tests FAIL) and `scripts/repro_concurrency_attribution.py`
  (exits 1 = REPRODUCED, prints OBSERVED vs EXPECTED).

### Secondary defect surfaced (out of scope — do NOT fix here)
While building a threaded harness that exercises the *real* `SyncCircuitBreaker`,
the worker-thread path raised
`RuntimeError: <asyncio.locks.Lock ...> is bound to a different event loop`
from `SyncCircuitBreaker._run`. The adapter feedback hooks catch and swallow
this, so even outside the `_last_decision` bug, circuit-breaker feedback can
silently fail to record when the hook runs on a thread whose loop differs from
the one that bound the breaker's `asyncio.Lock`. That is a separate fault in
`circuit_breaker.py` (a forbidden file for PHASE 2.2) and is noted only for
triaging; it is not part of the Phase 2.2 reproduction target.

## Files added (allowed paths only)

- `tests/test_concurrency_attribution.py` — pytest harness (control + 4 repro
  tests). The repro tests **fail** under the current code, documenting the bug.
- `scripts/repro_concurrency_attribution.py` — standalone, pytest-free runner
  that prints OBSERVED vs EXPECTED and exits non-zero when corrupted.
- `DOCS/phase2_2_concurrency_attribution.md` — this report.

## How to run

```
cd C:/Users/aiaio/.hermes/plugins/hermes_routing
python -m pytest tests/test_concurrency_attribution.py -v
python scripts/repro_concurrency_attribution.py
```

Expected from pytest: `test_control_sequential_attribution_is_correct` PASSES;
the 4 interleave/stress tests FAIL (this is the intended signal — green means
correct, red means the bug is present). After a fix lands, all 5 should pass.
The standalone script prints OBSERVED vs EXPECTED and exits 1 (REPRODUCED).

## Test result summary

- `tests/test_concurrency_attribution.py`: 1 passed (control), 4 failed (repro).
- `scripts/repro_concurrency_attribution.py`: exits 1, prints
  `RESULT: REPRODUCED (FAIL)`, single-threaded interleave shows
  `{A_credited_to: beta, B_credited_to: hermes}`, threaded stress 40/40 corrupted.
- Pre-existing suite: 74 passed, 1 skipped (unchanged — no runtime file touched).

## Frozen-file verification

No frozen file was touched. The following were NOT modified:
`adapter.py, router.py, circuit_breaker.py, provider_gateway.py, config.py,
contract.py, models.py, telemetry.py, plugin.py, classifier.py, __init__.py,
pyproject.toml, router.yaml.example`.

Runtime files were only **imported and executed** (read-only), never edited.
The harness resets the adapter module caches (`_plugin`, `_router`,
`_last_decision`) and `config._config` per test, and does NOT call `register()`,
so the live `hermes` provider is never injected — making a mis-attribution to
`hermes` unambiguous.

## Recommendation (only — no fix applied)

Correlate the routing decision with the request across the middleware→hook
boundary using a per-request token (e.g. a contextvar or a request-scoped id
extractable from the hook payload), instead of a single module-global slot.
This keeps the feedback attribution correct under concurrency without changing
the routing decision logic. Implementing the fix is out of scope for PHASE 2.2
(reproduction only).

---

## PHASE 3 — Fix implementation

**Mode:** Controlled fix of the single reproduced defect, `adapter.py` only.
Pre-gate executed: `scripts/safety_gate.sh` (environment clean check), frozen-file
verification, `git` rollback tag `prechange-2026-07-12-phase3-concurrency-fix`,
and the CHANGE-IMPACT block was emitted before any edit.

### Change
- Replaced the single module-global `_last_decision` (one shared slot) with a
  per-request dict `_decisions: dict[str, dict]` keyed by Hermes' correlation id
  (`api_request_id` → `task_id` → `turn_id`), which Hermes passes to **both**
  `llm_request_middleware` (conversation_loop.py) and the feedback hooks
  (`post_api_request`, `api_request_error`). Distinct keys are written atomically
  under the GIL, so no lock is required.
- `_last_decision` is retained as a **backward-compat mirror**: it is still set
  on every middleware call, and `_consume_decision` falls back to it when no
  correlation id is present (id-less / legacy callers and tests). The mirror is
  consumed-and-cleared exactly as before, so existing id-less behaviour is
  unchanged.
- `_consume_decision` now `pop()`s the *single* matching entry (not the whole
  dict), so concurrent in-flight requests keep their own decisions while one
  request's hook clears only its own slot.

### Preserved invariants
- All self-healing / circuit-breaker feedback behaviour unchanged (failure hook
  still records to the *correct* provider).
- Fail-open behaviour unchanged.
- Streaming bypass unchanged (`_last_decision`/`_decisions` still written by the
  middleware regardless of `stream`).
- Auto-model bypass unchanged (the mirror is still set even when the model is
  unchanged).
- `_last_decision` mirror key names (`provider`, `route`) unchanged, so
  `tests/test_adapter_steps.py` assertions stay green.

### Verification (PHASE 3)
- `tests/test_concurrency_attribution.py`: **12 passed** (control + 4 original
  repro tests now pass + 7 new regression tests: overlapping middleware calls,
  overlapping success hooks, overlapping failure hooks, mixed success/failure,
  many concurrent requests, repeated stress execution, plus the original
  id-less legacy-collision guard which still documents the old behaviour).
- `scripts/repro_concurrency_attribution.py`: exits **0**, prints
  `RESULT: FIXED (PASS)`, single-threaded interleave shows
  `{A_alpha:1, A_beta:0, A_hermes:0, B_beta:1, B_hermes:0}`, threaded stress
  0/40 corrupted.
- Full suite: **85 passed, 1 skipped** (no regression).
- Deployed wheel rebuilt (`python -m build --wheel` → uninstall →
  `pip install --no-deps dist/*.whl`) and re-verified from the installed
  package.

### Files changed
- `adapter.py` — runtime fix (permitted scope only).
- `tests/test_concurrency_attribution.py` — harness extended (repro + regression).
- `scripts/repro_concurrency_attribution.py` — now demonstrates the fix (PASS).
- `DOCS/phase2_2_concurrency_attribution.md` — this section.

### Secondary defect (still out of scope)
The `SyncCircuitBreaker._run` "bound to a different event loop" fault surfaced in
PHASE 2.2 is **not** addressed here — it lives in `circuit_breaker.py` (forbidden
file for this controlled phase) and the feedback hooks already swallow/guard it.
It remains a separate triage item.

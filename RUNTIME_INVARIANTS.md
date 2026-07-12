# Hermes Routing — Runtime Invariants

This document enumerates every invariant currently protecting the Hermes
Routing runtime. Line references are against the v1.0.0 source as of the
production baseline (adapter.py anchors reflect the Phase 3.1 state). Each
invariant has a regression test in `tests/test_immunity.py` and/or a static
check in `scripts/audit_invariants.py`. The authoritative frozen list is
DOCS/DO_NOT_BREAK.md §B; this file expands on the *meaning and assumptions* of
each invariant for maintainers.

---

## 1. Fail-open behaviour

- **Middleware passthrough.** If `Router.decide()` raises, `llm_request_middleware`
  logs `Routing decision failed (...); passing request through unchanged.` and
  returns `None` (adapter.py:236-237). The request proceeds untouched — routing
  failure must never break the user's request.
- **Hook resilience.** `post_api_request_hook` and `api_request_error_hook`
  wrap attribution in try/except and never raise (adapter.py:422,440). A
  telemetry/circuit-breaker error must never propagate into the request path.
- **No silent simplification.** The fail-open branch is NOT allowed to become a
  bare `except: pass` that hides *routing* success/failure — it only guards the
  feedback/attribution step. This is pinned by `test_middleware_fail_open_passthrough`
  and `test_feedback_hooks_never_raise`.

## 2. Streaming bypass

- Requests where `stream=True` **or** the model name contains `*auto*`
  (auto-model) bypass routing unchanged (adapter.py:189 `if streaming or
  auto_model:`). The middleware returns the request without calling `decide()`
  or rewriting `model`. The `_routed_by_plugin` marker is still set (so feedback
  can no-op safely) but the provider/model is whatever the caller supplied.
- Pinned by `test_streaming_bypass_unchanged` and `test_auto_model_bypass_unchanged`.
- Assumption: the Hermes host honours the returned request as-is for streamed
  and auto-model calls; the plugin must not inject routing there.

## 3. Auto-model bypass

- Covered by the same branch as streaming (adapter.py:189). Any model string
  containing `auto` (e.g. `auto`, `auto-coding`) is **not** re-routed. Only the
  explicit model from `decide()` replaces `request["model"]` for normal calls
  (adapter.py:247).

## 4. Serialization guarantees

- `model_dump()` on every response/dataclass (ChatCompletionRequest,
  StreamChoice, ChatCompletionResponse, TokenUsage) returns a JSON-serializable
  dict via `dataclasses.asdict` + recursive JSON sanitization (models.py).
  Pinned by `test_model_dump_json_serializable` and `test_model_dump_no_secrets`.
- `StreamChoice` preserves `message` and `delta` fields for client compatibility
  (models.py:323-332); pinned by `test_streamchoice_preserves_message_and_delta`.
- Assumption: any new dataclass added to the response path MUST implement
  `model_dump()` the same way, or the JSON-serializable invariant regresses.

## 5. Provider selection

- The routing decision is produced by `Router.decide()` — the **synchronous**
  oracle (router.py:902-953) — NOT `Router.route()` (the async path). The
  adapter never awaits; it calls `decide()` to stay off the event loop.
  Pinned by `test_decide_is_sync_oracle`.
- `decide()` returns `provider`, `model`, `base_url`, `route`, `reason`. Only
  `model` is written back into the request (adapter.py:247). `base_url`/`api_key`
  are NEVER injected into the request kwargs (adapter.py:187-195,
  provider_gateway.py:181) — pinned by `test_adapter_never_injects_secrets` and
  `test_gateway_payload_has_no_secrets`.

## 6. Retry behaviour

- Retries / fallback chains are driven by `provider_gateway.py` on the original
  request. The adapter does not manage retry loops; it sets the chosen model and
  returns. Fallback-provider execution does not re-enter `llm_request_middleware`,
  so the per-request decision map key is stable for the request's lifetime.
- Assumption: a retry uses the same correlation id as the original middleware
  call, so its feedback hook still resolves the same `_decisions` entry.

## 7. Circuit-breaker guarantees

- Per-provider `CircuitBreaker` with OPEN / HALF_OPEN / CLOSED states, SQLite-
  persisted across restarts (circuit_breaker.py).
- The adapter records success/failure via `SyncCircuitBreaker`, which runs the
  async CB inside a `ThreadPoolExecutor` with a **per-thread**
  `asyncio.new_event_loop()` (circuit_breaker.py:288-324). This avoids the
  "event loop already running" error when the feedback hook runs inside the
  host's running loop. Pinned by `test_sync_cb_runs_inside_running_loop`.
- Known accepted risk (R2 in RELEASE_NOTES): if a hook runs on a thread whose
  loop differs from the one that bound the CB's `asyncio.Lock`, `_run` may raise
  "bound to a different event loop"; the hook already swallows this, so CB
  feedback can silently skip in that narrow case. Triaged, not fixed.

## 8. Budget reconciliation

- `SyncBudget` (router.py) enforces daily/monthly spend limits per route
  (Step 3). Reconciliation reads telemetry; a request whose route is over budget
  is routed to the fallback route. Budget state is derived from the same
  per-request decision map + telemetry, so mis-attribution (the Phase 2.2 bug)
  would have distorted budgets — now corrected by per-request correlation keys.

## 9. Entry-point contracts

- `hermes.plugins` → `routing = hermes_routing.plugin:HermesRoutingPlugin`
  (plugin.py). Hermes discovers the plugin here.
- `hermes_agent.plugins` → `hermes_routing = hermes_routing.adapter` (must expose
  `register(ctx)`). This is the **real host contract** — Hermes Agent calls
  `adapter.register(ctx)` to obtain the middleware + hooks. Pinned by
  `test_entry_points_present` (static + runtime).
- Assumption: the host always calls `register(ctx)` exactly once at startup and
  then invokes `llm_request_middleware` / `post_api_request_hook` /
  `api_request_error_hook` for each request, threading the correlation id through.

## 10. Request attribution lifecycle (Phase 3 / 3.1)

- **Insert.** `llm_request_middleware` computes
  `correlation_id = api_request_id or task_id or turn_id` (adapter.py:262-264).
  If id present: writes `_decisions[cid]` + `_decision_times[cid]` (monotonic
  timestamp) and runs `_reap_decisions()`; the legacy `_last_decision` mirror is
  **NOT** written. If id absent: writes `_last_decision` only (backward compat).
- **Consume.** Both feedback hooks call `_consume_decision` (adapter.py:318),
  which computes the same `correlation_id`. If id present: `pop`s both
  `_decisions[cid]` and `_decision_times[cid]`. If empty (no id / already
  consumed): falls back to (and clears) `_last_decision`.
- **Reap (orphan cleanup).** `_reap_decisions()` (adapter.py:62) drops entries
  older than `_DECISION_TTL_SECONDS` (300) and, if the map still exceeds
  `_DECISION_MAX_ENTRIES` (4096), evicts the oldest until it fits. Called on
  each insert, so an entry whose hook never fires cannot live beyond the TTL and
  the map can never exceed the cap.
- **Idempotency / duplicate hooks.** A duplicate hook call `pop`s an already-
  absent key → returns `{}` → falls back to mirror (None for id-bearing) → no
  raise, no resurrected entry.
- Invariants:
  - id-bearing requests NEVER read or write the legacy mirror (Issue 2, Phase 3.1).
  - every insert has exactly one matching removal (hook consume OR TTL reap),
    symmetric across both maps → no permanent growth, no leak.

## 11. Concurrency assumptions

- The decision map and timestamp map are plain module globals with **no lock**.
  Individual `dict.__setitem__` / `dict.pop` are atomic under the CPython GIL,
  and per-id keying means concurrent id-bearing requests write/pop distinct keys
  — no cross-request clobber (the Phase 2.2 fix).
- The residual non-thread-safe state is `_last_decision` (id-less mirror) ONLY.
  Accepted because the real Hermes runtime always supplies a correlation id and
  never reaches the id-less branch.
- The middleware and hooks run on the host's event loop / worker threads. The
  adapter must not create its own event loop (hence `SyncCircuitBreaker`'s
  per-thread loop). No blocking call is made on the host's loop.

---

## Static audit coverage

`scripts/audit_invariants.py` (parser-aware, uses `ast` + `tomllib`, never blind
text edits) verifies: contract header guard, both entry points, adapter seam
(no `base_url`/`api_key` injection, `_routed_by_plugin` popped, streaming/auto-
model bypass present), `model_dump` uses `dataclasses.asdict`, circuit-breaker
worker-thread escape present, and fail-open `return None` present. It exits non-
zero on any violation so it can gate CI / pre-change checks.

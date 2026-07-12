# PHASE 3.1 — Hardening the Per-Request Decision Map (adapter.py)

## Context
The PHASE 3 fix replaced the single global `_last_decision` slot with the
per-request dict `_decisions` keyed by Hermes' correlation id
(`api_request_id` → `task_id` → `turn_id`), fixing the PHASE 2.2 cross-request
overwrite. The post-fix audit found two MEDIUM issues that this change closes.

No routing logic, serialization, provider selection, retry logic, streaming,
auto-model bypass, or public contracts were touched. The only file changed is
`adapter.py` (the single authorized Hermes integration seam), plus tests.

---

## Issue 1 — Orphaned entries / unbounded growth (MEDIUM)

### Why a leak was possible
Insertion happened at `llm_request_middleware` (after a successful `decide()`)
keyed by correlation id. The ONLY removal was the `pop()` inside
`_consume_decision`, driven by the feedback hooks. If a request was cancelled,
dropped, or Hermes simply never emitted `post_api_request`/`api_request_error`
for it, its entry was never popped and lived for the process lifetime. The map
had no TTL, no cap, and no sweeper — so those orphans accumulated without bound.

### Chosen strategy: synchronous TTL sweep + hard-cap eviction
Justified against the alternatives:
- **Weak references** — rejected. The values are plain dicts with no owning
  object to weakly reference; the key (correlation id) outlives the request and
  there is no GC signal tied to request completion. Wrong tool for a
  request-scoped stash.
- **Background thread / janitor** — rejected. The runtime already has a
  separate event-loop / circuit-breaker threading concern (the "bound to a
  different event loop" defect). Adding another background thread to the hot
  path invites new cross-thread interaction bugs and complicates the single
  thread event-loop model Hermes actually uses.
- **Synchronous TTL sweep + hard cap on the insert path** — CHOSEN. Deterministic,
  lock-free, no new threads. A real feedback hook fires within milliseconds,
  far inside the 300s TTL, so an in-flight request is never swept. Two nets:
  1. **TTL** — entries older than `_DECISION_TTL_SECONDS` (300s) are
     discarded. Catches requests whose hook never fired.
  2. **Hard cap** — if the map still exceeds `_DECISION_MAX_ENTRIES` (4096)
     after the sweep, oldest entries (by insertion time) are evicted until it
     fits. Guarantees a fixed upper bound regardless of request volume or hook
     behaviour.

A companion map `_decision_times` records the monotonic insertion timestamp for
each id; it is kept in strict lock-step with `_decisions` (set on insert,
cleared on consume and on reap) so the two can never drift in size.

### Lifecycle proof
- INSERT: middleware sets `_decisions[cid] = d` AND `_decision_times[cid] = t`,
  then calls `_reap_decisions()`.
- REMOVE (normal): a feedback hook calls `_consume_decision`, which pops both
  `_decisions[cid]` and `_decision_times[cid]`.
- REMOVE (orphan): entry ages past TTL; the next `_reap_decisions()` (on a
  later insert, or an explicit sweep) pops both maps.
Every insert therefore has exactly two possible matching removals, both symmetric
across both maps ⇒ no permanent growth, no request leak, no stale entry can
survive a TTL sweep.

---

## Issue 2 — Legacy `_last_decision` mirror dependence (MEDIUM)

### Required behaviour
- Requests carrying a correlation ID must NEVER read or write the single-slot
  `_last_decision` mirror.
- The mirror is retained ONLY for genuinely id-less callers (legacy Hermes
  paths / some tests), preserving backward compatibility.
- Exactly when the mirror is used must be documented.

### Change
- `llm_request_middleware` now branches on `correlation_id`:
  - **id present** → write ONLY `_decisions[cid]` (+ timestamp); the mirror is
    intentionally NOT written. This removes the residual PHASE 2.2 clobber
    channel: id-bearing requests can no longer overwrite each other through the
    shared global slot.
  - **id absent** → write ONLY `_last_decision` (the legacy mirror), exactly as
    before. Not concurrency-safe by design, but the primary Hermes runtime
    always supplies a correlation id and never reaches this branch.
- `_consume_decision` still falls back to (and clears) the mirror only when no
  correlation id is present. The docstring now states precisely: the mirror is
  used ONLY for id-less requests; id-bearing requests resolve entirely from
  their own `_decisions` entry and leave the mirror untouched.

### Backward-compatibility proof
- An id-less request produces identical behaviour to pre-3.1: mirror set on
  middleware, read-and-cleared on hook, per-request map untouched.
- An id-bearing request no longer populates the mirror, but it never *read* the
  mirror either (resolution is from `_decisions`), so its own attribution is
  unchanged and correct. The only behavioural delta is that two interleaved
  id-less requests still clobber — which was the documented, accepted legacy
  limitation; id-bearing requests (the real runtime) are now fully isolated.

---

## Tests added (tests/test_phase3_1_hardening.py)
- `test_id_bearing_request_does_not_populate_mirror`
- `test_id_bearing_request_never_reads_mirror`
- `test_id_less_request_uses_mirror_only` (backward compat)
- `test_request_cancelled_after_middleware_reaped_by_ttl`
- `test_missing_feedback_hook_does_not_grow_map_unboundedly`
- `test_hard_cap_bounds_map_under_continuous_orphans`
- `test_duplicate_feedback_hook_is_safe_and_clears`
- `test_long_running_stress_bounded_memory`

Plus two assertions in `tests/test_concurrency_attribution.py` updated to the
new contract (id-bearing request must NOT populate `_last_decision`).

## Verification
- `scripts/audit_invariants.py` — all static invariants OK.
- `tests/test_immunity.py` — 18 passed (frozen-source failure boundaries intact).
- Full `pytest -m "not network"` — 93 passed.
- Wheel build/install + entry-point verification — OK.
- Rollback anchor: tag `prechange-20260712-132544` → stash `5a98e77`.

## Remaining known risks (not addressed — out of scope)
1. The legacy id-less mirror remains a single non-thread-safe slot; two
   concurrent id-less requests can still mis-attribute. Accepted: the real
   Hermes runtime always supplies a correlation id.
2. `_decisions` is a plain module global with no lock. Individual `setitem`/
   `pop` are atomic CPython bytecode but a callback that runs during another
   callback's insert is still safe by key isolation; no OS-level race on a
   single key is introduced by this change.
3. TTL value (300s) assumes a hook fires within that window. In-flight normal
   requests are milliseconds-scale, so the window is 6 orders of magnitude
   larger than necessary — chosen conservatively to never sweep live work.

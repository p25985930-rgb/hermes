"""PHASE 2.2 / PHASE 3 — Concurrency attribution reproduction + regression harness.

Goal: prove that ``_last_decision`` feedback attribution could be corrupted
under concurrent requests (PHASE 2.2), and that the PHASE 3 fix (per-request
keying by Hermes' correlation id) makes it correct and concurrency-safe.

This suite drives the *real* adapter hooks (``llm_request_middleware`` +
``post_api_request_hook`` / ``api_request_error_hook``) against a temp config
with two distinct providers (``alpha`` and ``beta``) so each request receives a
*different* routing decision. It then reproduces the exact interleaving and
measures:

  * was success/failure attributed to the correct provider?
  * was the stash overwritten by a concurrent request?
  * did circuit-breaker counters change correctly?
  * did any exception occur?

It deliberately asserts the *correct* (expected) attribution. After the PHASE 3
fix the 2.2 reproduction tests PASS when the requests carry distinct
correlation ids; a "legacy / id-less" test proves the original bug still
appears when no correlation id is supplied (regression guard for the fallback
path). New PHASE 3 regression tests cover overlapping middleware/success/
failure hooks, mixed outcomes, many concurrent requests, and repeated stress.

The fixed shared state is ``adapter._decisions`` (dict keyed by correlation id)
with ``adapter._last_decision`` retained as a backward-compat mirror.

NOTE ON CONCURRENCY MODEL
-------------------------
Hermes interleaves the ``llm_request`` middleware and the
``post_api_request`` / ``api_request_error`` hooks as callbacks within a single
event loop, so the *primary* reproduction is the single-threaded interleave
(ordering of calls), which needs no OS threads and faithfully matches the real
runtime ordering. A threaded harness is ALSO included to prove the fix holds
across true OS threads; for that path we capture attribution via an in-test stub
of ``router._sync_cb`` (no asyncio) to avoid a *separate* defect —
``SyncCircuitBreaker`` raising "bound to a different event loop" inside worker
threads — which would otherwise mask the attribution result. The in-test stub is
test code only; no runtime file is edited.
"""

import sys
import tempfile
import threading
import types
from pathlib import Path

import pytest

# Import the *deployed* package (the wheel Hermes actually runs) so we
# reproduce the real runtime behaviour. This resolves to site-packages on this
# host, which is exactly what ships in production.
plugin_dir = Path("C:/Users/aiaio/.hermes/plugins/hermes_routing")
sys.path.insert(0, str(plugin_dir / "hermes_routing"))

from hermes_routing import adapter  # noqa: E402
from hermes_routing.config import RouteConfig  # noqa: E402
from hermes_routing.circuit_breaker import CircuitBreakerState  # noqa: E402
from hermes_routing.models import ProviderHealth, CircuitState  # noqa: E402

# Two providers that ONLY answer for a distinct model, so the routing oracle
# deterministically picks a different provider per request:
#   * alpha  -> models ["m-code"]  -> selected for the CODE route
#   * beta   -> models ["m-chat"]  -> selected for the CHAT route
_YAML = """\
providers:
  alpha:
    tier: local
    base_url: http://localhost:11434/v1
    api_key_env: ALPHA_KEY
    models: [m-code]
    supports_streaming: true
    supports_tools: true
    supports_vision: false
    max_context: 8192
    pricing_per_1k_in: 0.0
    pricing_per_1k_out: 0.0
    rpm_limit: 1000
    tpm_limit: 1000000
  beta:
    tier: paid
    base_url: https://api.beta.example/v1
    api_key_env: BETA_KEY
    models: [m-chat]
    supports_streaming: true
    supports_tools: true
    supports_vision: false
    max_context: 8192
    pricing_per_1k_in: 0.0
    pricing_per_1k_out: 0.0
    rpm_limit: 1000
    tpm_limit: 1000000
routes:
  chat:
    policy: balanced
  code:
    policy: best_quality
  reasoning:
    policy: best_quality
classification:
  enabled: true
  model: alpha
  threshold: 0.7
  fallback_route: chat
circuit_breaker:
  failure_threshold: 5
  success_threshold: 2
  timeout_seconds: 30.0
  half_open_max_calls: 3
telemetry:
  enabled: true
  retention_days: 30
  batch_size: 100
  flush_interval_seconds: 5.0
budgets:
  chat:
    daily_limit_usd: 100.0
    monthly_limit_usd: 1000.0
    alert_threshold_pct: 0.8
  code:
    daily_limit_usd: 100.0
    monthly_limit_usd: 1000.0
    alert_threshold_pct: 0.8
  default:
    daily_limit_usd: 100.0
    monthly_limit_usd: 1000.0
    alert_threshold_pct: 0.8
"""

# Request A: a CODE-intent message asking for model m-code -> expects provider=alpha.
# Carries a distinct correlation id (matching what Hermes passes to both the
# middleware and the feedback hooks).
REQ_A = dict(
    request={"model": "m-code"},
    model="m-code",
    messages=[{"role": "user", "content": "Write a Python function to sort a list"}],
    tools=None,
    stream=False,
    task_id="task-A",
    turn_id="turn-A",
    api_request_id="req-A",
)
# Request B: a CHAT-intent message asking for model m-chat -> expects provider=beta.
REQ_B = dict(
    request={"model": "m-chat"},
    model="m-chat",
    messages=[{"role": "user", "content": "Hello, how are you today?"}],
    tools=None,
    stream=False,
    task_id="task-B",
    turn_id="turn-B",
    api_request_id="req-B",
)
# Id-less variants (legacy / fallback path) — these still exercise the single
# global mirror and must NOT collide within a single request's lifetime.
REQ_A_LEGACY = {k: v for k, v in REQ_A.items() if k not in ("task_id", "turn_id", "api_request_id")}
REQ_B_LEGACY = {k: v for k, v in REQ_B.items() if k not in ("task_id", "turn_id", "api_request_id")}


class _AttrCapture:
    """Faithful no-asyncio stub of router._sync_cb. Uses the REAL dataclasses
    for get_health/get_state so the routing oracle (decide()) keeps working and
    the _last_decision stash is set normally; only record_success/record_failure
    are intercepted to capture the *provider argument* each hook hands over.
    This isolates the Phase 2.2 attribution bug from the separate
    'bound to a different event loop' defect in SyncCircuitBreaker."""

    def __init__(self):
        self.calls = []  # list of ("success"|"failure", provider)

    def record_success(self, provider, *a, **k):
        self.calls.append(("success", provider))

    def record_failure(self, provider, error="", *a, **k):
        self.calls.append(("failure", provider))

    def get_health(self, provider, *a, **k):
        return ProviderHealth(provider=provider, state=CircuitState.CLOSED)

    def get_state(self, provider, *a, **k):
        st = CircuitBreakerState(provider=provider)
        st.state = CircuitState.CLOSED
        st.successes = 0
        return st

    def can_execute(self, provider, *a, **k):
        return True, "stub"

    def reset(self, provider, *a, **k):
        pass


@pytest.fixture
def built_adapter_two_providers():
    """Build a real adapter plugin against a temp config with alpha+beta."""
    tmp = Path(tempfile.mkdtemp())
    yaml_path = tmp / "router.yaml"
    yaml_path.write_text(_YAML, encoding="utf-8")

    cfg = RouteConfig(yaml_path)
    cfg.replace_raw("telemetry", "db_path", str(tmp / "telemetry.db"))
    import hermes_routing.config as cfgmod

    cfgmod._config = cfg

    # Reset adapter module caches and build the plugin core (NOTE: we do NOT
    # call register(), so the live 'hermes' provider is never injected; this
    # makes a mis-attribution to 'hermes' unambiguous).
    adapter._plugin = None
    adapter._router = None
    adapter._decisions = {}
    adapter._last_decision = None
    plugin = adapter._get_plugin()

    # Sanity: ensure the oracle really routes A->alpha, B->beta in isolation.
    # REQ_A/REQ_B carry a correlation id, so the NEW contract is that the
    # per-request map is populated but the id-less mirror is NOT (PHASE3.1,
    # Issue2: id-bearing requests must never depend on the global slot).
    da = adapter.llm_request_middleware(**REQ_A)
    assert da is not None
    assert adapter._last_decision is None, (
        "id-bearing request must NOT populate the legacy mirror: %r" % adapter._last_decision
    )
    assert adapter._decisions["req-A"]["provider"] == "alpha"
    adapter._decisions = {}
    adapter._last_decision = None
    db = adapter.llm_request_middleware(**REQ_B)
    assert db is not None
    assert adapter._last_decision is None, (
        "id-bearing request must NOT populate the legacy mirror: %r" % adapter._last_decision
    )
    assert adapter._decisions["req-B"]["provider"] == "beta"
    adapter._decisions = {}
    adapter._last_decision = None

    yield plugin, tmp

    adapter._plugin = None
    adapter._router = None
    adapter._decisions = {}
    adapter._last_decision = None
    cfgmod._config = None
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)


def _cb_successes(provider: str) -> int:
    return adapter._plugin._router._sync_cb.get_state(provider).successes


def test_control_sequential_attribution_is_correct(built_adapter_two_providers):
    """Control: when each request fully completes before the next starts,
    attribution must be correct (alpha +1, beta +1, hermes +0)."""
    plugin, _ = built_adapter_two_providers

    alpha_s0, beta_s0, hermes_s0 = _cb_successes("alpha"), _cb_successes("beta"), _cb_successes("hermes")

    # Request A: middleware -> hook, fully before B.
    adapter.llm_request_middleware(**REQ_A)
    # Read A's provider from its OWN per-request entry (id-bearing request
    # must NOT rely on the legacy mirror under PHASE3.1, Issue2).
    a_provider = adapter._decisions["req-A"]["provider"]
    adapter.post_api_request_hook(api_request_id="req-A", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-code")
    # complete B
    adapter.llm_request_middleware(**REQ_B)
    b_provider = adapter._decisions["req-B"]["provider"]
    adapter.post_api_request_hook(api_request_id="req-B", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-chat")

    assert a_provider == "alpha"
    assert b_provider == "beta"
    assert _cb_successes("alpha") == alpha_s0 + 1
    assert _cb_successes("beta") == beta_s0 + 1
    assert _cb_successes("hermes") == hermes_s0  # never credited


def test_interleaved_misattribution_reproduces(built_adapter_two_providers):
    """PHASE 2.2 exact sequence, NOW with per-request correlation ids
    (faithful to the real event-loop callback ordering):

      1. A enters llm_request_middleware (req-A) -> _decisions["req-A"] = alpha
      2. B enters llm_request_middleware (req-B) -> _decisions["req-B"] = beta
      3. A's post_api_request_hook (req-A)       -> looks up "req-A" -> alpha
      4. B's post_api_request_hook (req-B)       -> looks up "req-B" -> beta

    Each hook passes its own api_request_id, so the stash is NOT overwritten.
    This PASSES after the PHASE 3 fix (correct attribution under interleaving).
    """
    plugin, _ = built_adapter_two_providers
    alpha_s0, beta_s0, hermes_s0 = _cb_successes("alpha"), _cb_successes("beta"), _cb_successes("hermes")

    # 1. A middleware (req-A)
    adapter.llm_request_middleware(**REQ_A)
    assert adapter._decisions["req-A"]["provider"] == "alpha"
    # 2. B middleware (req-B) — independent key, no clobber
    adapter.llm_request_middleware(**REQ_B)
    assert adapter._decisions["req-B"]["provider"] == "beta"
    assert adapter._decisions["req-A"]["provider"] == "alpha"  # still intact
    # 3. A hook (req-A -> alpha)
    adapter.post_api_request_hook(api_request_id="req-A", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-code")
    a_credited = _cb_successes("alpha") - alpha_s0  # expect 1
    # 4. B hook (req-B -> beta)
    adapter.post_api_request_hook(api_request_id="req-B", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-chat")
    b_credited = _cb_successes("beta") - beta_s0     # expect 1
    hermes_credited = _cb_successes("hermes") - hermes_s0  # expect 0

    observed = {
        "A_credited_to": "alpha" if a_credited == 1 else ("beta" if b_credited == 0 else "unknown"),
        "B_credited_to": "beta" if b_credited == 1 else "hermes",
        "alpha_successes_delta": a_credited,
        "beta_successes_delta": b_credited,
        "hermes_successes_delta": hermes_credited,
    }
    expected = {
        "A_credited_to": "alpha",
        "B_credited_to": "beta",
        "alpha_successes_delta": 1,
        "beta_successes_delta": 1,
        "hermes_successes_delta": 0,
    }
    print("\nOBSERVED:", observed)
    print("EXPECTED:", expected)
    assert observed == expected, f"Attribution corrupted under concurrency: {observed} != {expected}"


def test_interleaved_legacy_no_id_still_collides(built_adapter_two_providers):
    """Regression guard for the FALLBACK (id-less / legacy) path.

    When the middleware and hooks receive no correlation id, attribution still
    falls back to the single global mirror and is NOT concurrency-safe — this
    documents the inherited limitation of the legacy path (not the primary
    Hermes runtime, which always supplies an id). It asserts the *buggy*
    behaviour so we notice if the fallback semantics ever silently change.
    """
    plugin, _ = built_adapter_two_providers
    # No api_request_id / task_id / turn_id -> mirror path.
    adapter.llm_request_middleware(**REQ_A_LEGACY)
    adapter.llm_request_middleware(**REQ_B_LEGACY)  # overwrites mirror
    # A's hook reads whatever is in the mirror (beta) then clears it.
    adapter.post_api_request_hook(usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-code")
    # B's hook finds the mirror cleared -> falls back to default live provider.
    provider_b = adapter._consume_decision(model="m-chat")
    assert provider_b[0] == adapter._live_provider_key, "legacy id-less path must still fall back to live provider"


def test_interleaved_last_decision_overwritten(built_adapter_two_providers):
    """PHASE 3: each request's routing decision must remain retrievable by its
    own feedback hook. With per-request keying, B's middleware no longer
    clobbers A's entry — A's decision is still present under "req-A" when A's
    hook runs. PASSES after the fix."""
    plugin, _ = built_adapter_two_providers
    adapter.llm_request_middleware(**REQ_A)
    a_stash = dict(adapter._decisions["req-A"])
    adapter.llm_request_middleware(**REQ_B)
    b_stash = dict(adapter._decisions["req-B"])
    # The safe contract: A's entry must still be intact for A's hook.
    assert a_stash["provider"] == "alpha"
    assert b_stash["provider"] == "beta"
    assert adapter._decisions["req-A"]["provider"] == "alpha", (
        "A's decision was overwritten by B's middleware before A's hook ran"
    )

def _threaded_interleave(capture: _AttrCapture):
    """Deterministic threaded interleave using barriers.

    Each middleware carries a distinct correlation id and each hook passes the
    SAME id back (matching how Hermes correlates middleware -> hook). The
    router's _sync_cb is replaced by ``capture`` (no asyncio) so attribution is
    recorded deterministically. Returns the capture after one run.
    """
    # Barriers force the ordering:
    #   A: mw_A (req-A) -> wait (B mw done) -> hook_A (req-A)
    #   B: wait (A mw done) -> mw_B (req-B) -> hook_B (req-B)
    b_a_mw = threading.Barrier(2)
    b_b_mw = threading.Barrier(2)

    def run_a():
        adapter.llm_request_middleware(**REQ_A)   # stash["req-A"] = alpha
        b_a_mw.wait()                              # both middlewares entered
        b_b_mw.wait()                              # B has its own stash too
        adapter.post_api_request_hook(api_request_id="req-A", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-code")

    def run_b():
        b_a_mw.wait()                              # A middleware done
        adapter.llm_request_middleware(**REQ_B)   # stash["req-B"] = beta
        b_b_mw.wait()
        adapter.post_api_request_hook(api_request_id="req-B", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-chat")

    ta = threading.Thread(target=run_a)
    tb = threading.Thread(target=run_b)
    ta.start()
    tb.start()
    ta.join()
    tb.join()


def test_threaded_interleave_safe(built_adapter_two_providers):
    """Threaded harness: force the exact A/B interleaving across true OS
    threads. With per-request correlation ids, attribution is correct
    (A->alpha, B->beta) => PASSES after the fix."""
    plugin, _ = built_adapter_two_providers
    capture = _AttrCapture()
    router = adapter._plugin._router
    real_cb = router._sync_cb
    router._sync_cb = capture  # attribute captured via a no-asyncio stub
    try:
        adapter._decisions = {}
        adapter._last_decision = None
        _threaded_interleave(capture)
    finally:
        router._sync_cb = real_cb

    # Correct (per-request-safe) expectation.
    print("\nTHREADED OBSERVED CALLS:", capture.calls)
    assert capture.calls[0] == ("success", "alpha"), f"A success mis-credited: {capture.calls}"
    assert capture.calls[1] == ("success", "beta"), f"B success mis-credited: {capture.calls}"


def test_threaded_stress_misattribution_rate(built_adapter_two_providers):
    """Stress: run the interleaved scenario N times. With per-request
    correlation ids, attribution must be correct EVERY run => PASSES after the
    fix (was 100% corrupted under the bug)."""
    plugin, _ = built_adapter_two_providers
    router = adapter._plugin._router
    real_cb = router._sync_cb
    iterations = 40
    corrupted = 0
    try:
        for _ in range(iterations):
            capture = _AttrCapture()
            router._sync_cb = capture
            adapter._decisions = {}
            adapter._last_decision = None
            _threaded_interleave(capture)
            correct = (capture.calls[0] == ("success", "alpha") and capture.calls[1] == ("success", "beta"))
            if not correct:
                corrupted += 1
    finally:
        router._sync_cb = real_cb
    print(f"\nSTRESS: {corrupted}/{iterations} runs corrupted attribution")
    # Correct behaviour: zero corrupted runs.
    assert corrupted == 0, f"Attribution corrupted in {corrupted}/{iterations} runs"


def _run_one_request(provider_tag: str, capture: _AttrCapture, router, success: bool):
    """Drive one full request (middleware -> hook) under correlation id
    ``provider_tag`` (req-<tag>), optionally failing, recording into ``capture``."""
    req = dict(REQ_A) if provider_tag == "alpha" else dict(REQ_B)
    req["api_request_id"] = f"req-{provider_tag}"
    req["task_id"] = f"task-{provider_tag}"
    req["turn_id"] = f"turn-{provider_tag}"
    req["messages"] = [{"role": "user", "content": f"req {provider_tag}"}]
    adapter.llm_request_middleware(**req)
    if success:
        adapter.post_api_request_hook(
            api_request_id=f"req-{provider_tag}",
            usage={"prompt_tokens": 10, "completion_tokens": 5},
            model=req["model"],
        )
    else:
        adapter.api_request_error_hook(api_request_id=f"req-{provider_tag}", model=req["model"], error={"message": "boom"})


def test_overlapping_middleware_calls(built_adapter_two_providers):
    """PHASE 3 regression: many requests' middleware calls overlap (each sets
    its own stash key) before any hook runs — none may clobber another."""
    plugin, _ = built_adapter_two_providers
    n = 12
    for i in range(n):
        tag = "alpha" if i % 2 == 0 else "beta"
        rid = f"req-{i}"
        req = dict(REQ_A) if tag == "alpha" else dict(REQ_B)
        req["api_request_id"] = rid
        adapter.llm_request_middleware(**req)
    for i in range(n):
        rid = f"req-{i}"
        tag = "alpha" if i % 2 == 0 else "beta"
        assert adapter._decisions[rid]["provider"] == tag, f"clobbered at {rid}"


def test_overlapping_success_hooks(built_adapter_two_providers):
    """PHASE 3 regression: interleave several middleware calls then fire all
    success hooks — each must credit its own provider."""
    plugin, _ = built_adapter_two_providers
    capture = _AttrCapture()
    router = adapter._plugin._router
    real_cb = router._sync_cb
    router._sync_cb = capture
    try:
        ids = []
        for i in range(8):
            tag = "alpha" if i % 2 == 0 else "beta"
            rid = f"req-{i}"
            req = dict(REQ_A) if tag == "alpha" else dict(REQ_B)
            req["api_request_id"] = rid
            adapter.llm_request_middleware(**req)
            ids.append((rid, tag))
        for rid, tag in reversed(ids):
            adapter.post_api_request_hook(
                api_request_id=rid,
                usage={"prompt_tokens": 10, "completion_tokens": 5},
                model=("m-code" if tag == "alpha" else "m-chat"),
            )
    finally:
        router._sync_cb = real_cb
    alphas = [c for c in capture.calls if c == ("success", "alpha")]
    betas = [c for c in capture.calls if c == ("success", "beta")]
    hermes = [c for c in capture.calls if c == ("success", "hermes")]
    assert len(alphas) == 4, capture.calls
    assert len(betas) == 4, capture.calls
    assert len(hermes) == 0, capture.calls


def test_overlapping_failure_hooks(built_adapter_two_providers):
    """PHASE 3 regression: failure hooks must credit the failing request's own
    provider (not a concurrent one)."""
    plugin, _ = built_adapter_two_providers
    capture = _AttrCapture()
    router = adapter._plugin._router
    real_cb = router._sync_cb
    router._sync_cb = capture
    try:
        ids = []
        for i in range(8):
            tag = "alpha" if i % 2 == 0 else "beta"
            rid = f"req-{i}"
            req = dict(REQ_A) if tag == "alpha" else dict(REQ_B)
            req["api_request_id"] = rid
            adapter.llm_request_middleware(**req)
            ids.append((rid, tag))
        for rid, tag in ids:
            adapter.api_request_error_hook(api_request_id=rid, model=("m-code" if tag == "alpha" else "m-chat"), error={"message": "boom"})
    finally:
        router._sync_cb = real_cb
    fails_alpha = [c for c in capture.calls if c == ("failure", "alpha")]
    fails_beta = [c for c in capture.calls if c == ("failure", "beta")]
    fails_hermes = [c for c in capture.calls if c == ("failure", "hermes")]
    assert len(fails_alpha) == 4, capture.calls
    assert len(fails_beta) == 4, capture.calls
    assert len(fails_hermes) == 0, capture.calls


def test_mixed_success_and_failure(built_adapter_two_providers):
    """PHASE 3 regression: a mix of successes and failures across concurrent
    requests must each hit their own provider, with no cross-contamination."""
    plugin, _ = built_adapter_two_providers
    capture = _AttrCapture()
    router = adapter._plugin._router
    real_cb = router._sync_cb
    router._sync_cb = capture
    try:
        plan = []
        for i in range(10):
            tag = "alpha" if i % 2 == 0 else "beta"
            rid = f"req-{i}"
            success = (i % 3) != 0
            req = dict(REQ_A) if tag == "alpha" else dict(REQ_B)
            req["api_request_id"] = rid
            adapter.llm_request_middleware(**req)
            plan.append((rid, tag, success))
        for rid, tag, success in plan:
            if success:
                adapter.post_api_request_hook(api_request_id=rid, usage={"prompt_tokens": 10, "completion_tokens": 5}, model=("m-code" if tag == "alpha" else "m-chat"))
            else:
                adapter.api_request_error_hook(api_request_id=rid, model=("m-code" if tag == "alpha" else "m-chat"), error={"message": "boom"})
    finally:
        router._sync_cb = real_cb
    expected = {("success", "alpha"): 0, ("success", "beta"): 0, ("failure", "alpha"): 0, ("failure", "beta"): 0}
    for rid, tag, success in plan:
        key = (("success" if success else "failure"), tag)
        expected[key] += 1
    counts = {k: capture.calls.count(k) for k in expected}
    assert counts == expected, f"{counts} != {expected}"
    assert ("success", "hermes") not in capture.calls
    assert ("failure", "hermes") not in capture.calls


def test_many_concurrent_requests(built_adapter_two_providers):
    """PHASE 3 regression: N concurrent requests each firing middleware + hook
    in separate threads. All must be attributed correctly."""
    plugin, _ = built_adapter_two_providers
    capture = _AttrCapture()
    router = adapter._plugin._router
    real_cb = router._sync_cb
    router._sync_cb = capture
    n = 20
    try:
        def worker(i):
            tag = "alpha" if i % 2 == 0 else "beta"
            _run_one_request(tag, capture, router, success=True)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        router._sync_cb = real_cb
    alphas = [c for c in capture.calls if c == ("success", "alpha")]
    betas = [c for c in capture.calls if c == ("success", "beta")]
    assert len(alphas) == n // 2, capture.calls
    assert len(betas) == n // 2, capture.calls
    assert ("success", "hermes") not in capture.calls


def test_repeated_stress_execution(built_adapter_two_providers):
    """PHASE 3 regression: repeat the concurrent batch many times to shake out
    any leak or residual cross-talk between shared decision-dict entries."""
    plugin, _ = built_adapter_two_providers
    router = adapter._plugin._router
    real_cb = router._sync_cb
    batches = 15
    n_per_batch = 16
    try:
        for b in range(batches):
            capture = _AttrCapture()
            router._sync_cb = capture
            adapter._decisions = {}
            adapter._last_decision = None

            def worker(i):
                tag = "alpha" if i % 2 == 0 else "beta"
                _run_one_request(tag, capture, router, success=(i % 4 != 3))

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_per_batch)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert ("success", "hermes") not in capture.calls, f"batch {b}: {capture.calls}"
            assert ("failure", "hermes") not in capture.calls, f"batch {b}: {capture.calls}"
            assert adapter._decisions == {}, f"batch {b}: leftover stash {adapter._decisions}"
    finally:
        router._sync_cb = real_cb

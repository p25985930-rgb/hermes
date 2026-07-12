"""PHASE 3.1 — hardening regression suite for the concurrency fix.

Targets the two issues raised by the post-fix audit of the PHASE 3 per-request
decision map ``adapter._decisions``:

  Issue 1 (orphan leak): a request whose middleware inserts an entry but whose
  feedback hook never fires must NOT grow the map without bound. Bounded by a
  TTL sweep + hard cap (``adapter._reap_decisions``).

  Issue 2 (legacy mirror): id-bearing requests must NEVER read or write the
  single-slot ``adapter._last_decision`` mirror. The mirror is used ONLY by
  genuinely id-less callers (legacy paths / some tests).

These tests build the *real* adapter (two distinct providers alpha/beta so each
request gets a different decision) and assert the new invariants directly.
"""

import sys
import time
import tempfile
from pathlib import Path

import pytest

plugin_dir = Path(__file__).parent.parent  # repo root IS the package
sys.path.insert(0, str(plugin_dir))

from hermes_routing import adapter  # noqa: E402
from hermes_routing.config import RouteConfig  # noqa: E402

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
  default:
    daily_limit_usd: 100.0
    monthly_limit_usd: 1000.0
    alert_threshold_pct: 0.8
"""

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
REQ_A_LEGACY = {k: v for k, v in REQ_A.items() if k not in ("task_id", "turn_id", "api_request_id")}


@pytest.fixture
def built_adapter():
    tmp = Path(tempfile.mkdtemp())
    yaml_path = tmp / "router.yaml"
    yaml_path.write_text(_YAML, encoding="utf-8")
    cfg = RouteConfig(yaml_path)
    cfg.replace_raw("telemetry", "db_path", str(tmp / "telemetry.db"))
    import hermes_routing.config as cfgmod
    cfgmod._config = cfg
    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    adapter._decisions = {}
    adapter._decision_times = {}
    plugin = adapter._get_plugin()
    yield plugin, tmp
    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    adapter._decisions = {}
    adapter._decision_times = {}
    cfgmod._config = None
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


# ── Issue 2: id-bearing requests never touch the mirror ─────────────────────

def test_id_bearing_request_does_not_populate_mirror(built_adapter):
    """A request carrying api_request_id/task_id/turn_id must write ONLY the
    per-request map and leave the legacy mirror untouched."""
    plugin, _ = built_adapter
    adapter.llm_request_middleware(**REQ_A)
    assert "req-A" in adapter._decisions
    assert adapter._decisions["req-A"]["provider"] == "alpha"
    # Mirror must remain None for id-bearing requests (Issue 2).
    assert adapter._last_decision is None, (
        "id-bearing request must not write _last_decision: %r" % adapter._last_decision
    )
    # And the hook consumes from the per-request map, not the mirror.
    adapter.post_api_request_hook(
        api_request_id="req-A", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-code"
    )
    assert "req-A" not in adapter._decisions


def test_id_bearing_request_never_reads_mirror(built_adapter):
    """Even if the mirror holds a stale value from elsewhere, an id-bearing hook
    must resolve from its own per-request entry and never fall back to the
    mirror (which would be a cross-request clobber)."""
    plugin, _ = built_adapter
    # Seed a deliberately wrong mirror value.
    adapter._last_decision = {"provider": "WRONG", "model": "x", "base_url": "", "route": "chat"}
    adapter.llm_request_middleware(**REQ_A)
    # The hook must credit alpha (from the per-request entry), NOT WRONG.
    capture = _AttrCapture()
    router = adapter._plugin._router
    real = router._sync_cb
    router._sync_cb = capture
    try:
        adapter.post_api_request_hook(
            api_request_id="req-A", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-code"
        )
    finally:
        router._sync_cb = real
    assert capture.calls == [("success", "alpha")], capture.calls


def test_id_less_request_uses_mirror_only(built_adapter):
    """A genuinely id-less request (legacy path) must still fall back to the
    single-slot mirror exactly as before — backward compatibility preserved."""
    plugin, _ = built_adapter
    adapter.llm_request_middleware(**REQ_A_LEGACY)
    assert adapter._last_decision is not None
    assert adapter._last_decision["provider"] == "alpha"
    # No per-request entry for an id-less request.
    assert adapter._decisions == {}
    # Hook consumes the mirror and clears it.
    adapter.post_api_request_hook(usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-code")
    assert adapter._last_decision is None


# ── Issue 1: orphaned entries cannot leak ───────────────────────────────────

def test_request_cancelled_after_middleware_reaped_by_ttl(built_adapter):
    """If the middleware inserts but the feedback hook never fires (request
    cancelled / dropped), the entry must be reaped once its TTL elapses and the
    map must return to empty (no permanent growth)."""
    plugin, _ = built_adapter
    adapter.llm_request_middleware(**REQ_A)
    assert "req-A" in adapter._decisions
    # Simulate time passing beyond the TTL; the next reap must evict it.
    future = time.monotonic() + adapter._DECISION_TTL_SECONDS + 1.0
    adapter._reap_decisions(now=future)
    assert "req-A" not in adapter._decisions
    assert "req-A" not in adapter._decision_times
    assert adapter._decisions == {}
    assert adapter._decision_times == {}


def test_missing_feedback_hook_does_not_grow_map_unboundedly(built_adapter):
    """Insert N entries whose hooks never fire; after the TTL the map is empty
    again (bounded, no leak)."""
    plugin, _ = built_adapter
    for i in range(50):
        req = dict(REQ_A)
        req["api_request_id"] = f"req-{i}"
        adapter.llm_request_middleware(**req)
    assert len(adapter._decisions) == 50
    # Advance beyond TTL and sweep.
    future = time.monotonic() + adapter._DECISION_TTL_SECONDS + 1.0
    adapter._reap_decisions(now=future)
    assert adapter._decisions == {}
    assert adapter._decision_times == {}


def test_hard_cap_bounds_map_under_continuous_orphans(built_adapter):
    """Even if the TTL cannot expire (every insert is 'now'), the hard cap keeps
    the map size fixed — proving the upper bound regardless of request volume."""
    plugin, _ = built_adapter
    cap = adapter._DECISION_MAX_ENTRIES
    n = cap * 3  # far beyond the cap, none reaped by TTL
    for i in range(n):
        req = dict(REQ_A)
        req["api_request_id"] = f"req-{i}"
        adapter.llm_request_middleware(**req)
    # The map can never exceed the cap.
    assert len(adapter._decisions) <= cap
    assert len(adapter._decision_times) <= cap
    assert len(adapter._decisions) == len(adapter._decision_times)


def test_duplicate_feedback_hook_is_safe_and_clears(built_adapter):
    """A duplicate hook invocation (pop already consumed the entry) must not
    raise, must fall back to mirror/id-less, and the entry must already be gone
    after the first call."""
    plugin, _ = built_adapter
    adapter.llm_request_middleware(**REQ_A)
    assert "req-A" in adapter._decisions
    # First hook consumes the entry.
    adapter.post_api_request_hook(
        api_request_id="req-A", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-code"
    )
    assert "req-A" not in adapter._decisions
    # Second (duplicate) hook: pop returns {} -> falls back to mirror (None here),
    # must not raise and must not resurrect an entry.
    adapter.post_api_request_hook(
        api_request_id="req-A", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-code"
    )
    assert "req-A" not in adapter._decisions


# ── Stress: bounded memory under sustained load ─────────────────────────────

def test_long_running_stress_bounded_memory(built_adapter):
    """Drive many requests; some complete (hook fires), some are orphaned
    (hook skipped). Under TTL + hard cap the map size stays bounded and, once
    enough real time passes, returns toward empty. Proves no unbounded growth."""
    plugin, _ = built_adapter
    cap = adapter._DECISION_MAX_ENTRIES
    batches = 30
    per_batch = 100
    max_seen = 0
    for b in range(batches):
        for i in range(per_batch):
            rid = f"b{b}-r{i}"
            req = dict(REQ_A)
            req["api_request_id"] = rid
            adapter.llm_request_middleware(**req)
            # Only ~half of requests fire their hook (the rest are orphans).
            if i % 2 == 0:
                adapter.post_api_request_hook(
                    api_request_id=rid, usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-code"
                )
        max_seen = max(max_seen, len(adapter._decisions))
    # Hard bound holds at all times.
    assert max_seen <= cap, f"map exceeded hard cap: {max_seen} > {cap}"
    # After a TTL sweep over all live entries, the map empties (orphans reaped).
    future = time.monotonic() + adapter._DECISION_TTL_SECONDS + 1.0
    adapter._reap_decisions(now=future)
    assert adapter._decisions == {}
    assert adapter._decision_times == {}


# ── Faithful attribute capture (no asyncio, isolates attribution) ───────────

class _AttrCapture:
    def __init__(self):
        self.calls = []

    def record_success(self, provider, *a, **k):
        self.calls.append(("success", provider))

    def record_failure(self, provider, error="", *a, **k):
        self.calls.append(("failure", provider))

    def get_health(self, provider, *a, **k):
        from hermes_routing.models import ProviderHealth, CircuitState
        return ProviderHealth(provider=provider, state=CircuitState.CLOSED)

    def get_state(self, provider, *a, **k):
        from hermes_routing.circuit_breaker import CircuitBreakerState
        st = CircuitBreakerState(provider=provider)
        st.state = CircuitState.CLOSED
        st.successes = 0
        return st

    def can_execute(self, provider, *a, **k):
        return True, "stub"

    def reset(self, provider, *a, **k):
        pass

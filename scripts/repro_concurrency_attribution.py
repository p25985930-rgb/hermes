"""PHASE 2.2 standalone reproduction — run WITHOUT pytest.

Usage:
    python C:/Users/aiaio/.hermes/plugins/hermes_routing/scripts/repro_concurrency_attribution.py

Drives the *real* adapter hooks (no runtime modification) against a temp
two-provider config and forces the PHASE 2.2 interleaving:

    1. A enters llm_request_middleware  -> stash = {provider: alpha}
    2. B enters llm_request_middleware  -> stash = {provider: beta}   (overwrite)
    3. A's hook runs                    -> reads beta + clears stash
    4. B's hook runs                    -> stash None -> 'hermes'

Prints OBSERVED vs EXPECTED attribution and exits non-zero when corrupted.
This mirrors the failing pytest cases; it is a deterministic repro, not a fix.

Concurrency model: the primary repro is a single-threaded interleave (the
real Hermes event-loop callback ordering). A threaded harness is included to
prove the module-global is unsafe across OS threads; for that path we capture
attribution via a no-asyncio stub of router._sync_cb to avoid a *separate*
defect (SyncCircuitBreaker "bound to a different event loop" inside worker
threads) masking the result. No runtime file is edited.
"""

import sys
import tempfile
import threading
import types
from pathlib import Path

HERE = Path("C:/Users/aiaio/.hermes/plugins/hermes_routing")
sys.path.insert(0, str(HERE / "hermes_routing"))

from hermes_routing import adapter  # noqa: E402
from hermes_routing.config import RouteConfig  # noqa: E402
from hermes_routing.circuit_breaker import CircuitBreakerState  # noqa: E402
from hermes_routing.models import ProviderHealth, CircuitState  # noqa: E402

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
  chat: {policy: balanced}
  code: {policy: best_quality}
  reasoning: {policy: best_quality}
classification: {enabled: true, model: alpha, threshold: 0.7, fallback_route: chat}
circuit_breaker: {failure_threshold: 5, success_threshold: 2, timeout_seconds: 30.0, half_open_max_calls: 3}
telemetry: {enabled: true, retention_days: 30, batch_size: 100, flush_interval_seconds: 5.0}
budgets:
  chat: {daily_limit_usd: 100.0, monthly_limit_usd: 1000.0, alert_threshold_pct: 0.8}
  code: {daily_limit_usd: 100.0, monthly_limit_usd: 1000.0, alert_threshold_pct: 0.8}
  default: {daily_limit_usd: 100.0, monthly_limit_usd: 1000.0, alert_threshold_pct: 0.8}
"""

REQ_A = dict(
    request={"model": "m-code"}, model="m-code", task_id="req-A",
    messages=[{"role": "user", "content": "Write a Python function to sort a list"}],
    tools=None, stream=False,
)
REQ_B = dict(
    request={"model": "m-chat"}, model="m-chat", task_id="req-B",
    messages=[{"role": "user", "content": "Hello, how are you today?"}],
    tools=None, stream=False,
)


class _AttrCapture:
    """Faithful no-asyncio stub of router._sync_cb. Uses the REAL dataclasses
    for get_health/get_state so the routing oracle (decide()) keeps working and
    the _last_decision stash is set normally; only record_success/record_failure
    are intercepted to capture the *provider argument* each hook hands over.
    This isolates the Phase 2.2 attribution bug from the separate
    'bound to a different event loop' defect in SyncCircuitBreaker."""

    def __init__(self):
        self.calls = []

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


def build():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "router.yaml").write_text(_YAML, encoding="utf-8")
    cfg = RouteConfig(tmp / "router.yaml")
    cfg.replace_raw("telemetry", "db_path", str(tmp / "telemetry.db"))
    import hermes_routing.config as cfgmod
    cfgmod._config = cfg
    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    adapter._get_plugin()
    return tmp


def succ(p):
    return adapter._plugin._router._sync_cb.get_state(p).successes


def run_sequential():
    adapter._decisions = {}
    adapter._last_decision = None
    a0, b0, h0 = succ("alpha"), succ("beta"), succ("hermes")
    adapter.llm_request_middleware(**REQ_A)
    a_provider = adapter._last_decision["provider"]
    adapter.post_api_request_hook(api_request_id="req-A", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-code")
    adapter.llm_request_middleware(**REQ_B)
    b_provider = adapter._last_decision["provider"]
    adapter.post_api_request_hook(api_request_id="req-B", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-chat")
    return dict(
        a_provider=a_provider, b_provider=b_provider,
        alpha_delta=succ("alpha") - a0, beta_delta=succ("beta") - b0, hermes_delta=succ("hermes") - h0,
    )


def run_interleaved():
    adapter._decisions = {}
    adapter._last_decision = None
    a0, b0, h0 = succ("alpha"), succ("beta"), succ("hermes")
    adapter.llm_request_middleware(**REQ_A)   # _decisions["req-A"] = alpha
    adapter.llm_request_middleware(**REQ_B)   # _decisions["req-B"] = beta (no clobber)
    adapter.post_api_request_hook(api_request_id="req-A", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-code")
    a_alpha = succ("alpha") - a0
    a_beta = succ("beta") - b0
    a_hermes = succ("hermes") - h0
    adapter.post_api_request_hook(api_request_id="req-B", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-chat")
    return dict(
        A_alpha=a_alpha, A_beta=a_beta, A_hermes=a_hermes,
        B_beta=(succ("beta") - b0 - a_beta), B_hermes=(succ("hermes") - h0 - a_hermes),
    )


def run_threaded():
    capture = _AttrCapture()
    router = adapter._plugin._router
    real_cb = router._sync_cb
    router._sync_cb = capture
    adapter._decisions = {}
    adapter._last_decision = None
    b_a_mw = threading.Barrier(2)
    b_b_mw = threading.Barrier(2)

    def run_a():
        adapter.llm_request_middleware(**REQ_A)
        b_a_mw.wait()
        b_b_mw.wait()
        adapter.post_api_request_hook(api_request_id="req-A", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-code")

    def run_b():
        b_a_mw.wait()
        adapter.llm_request_middleware(**REQ_B)
        b_b_mw.wait()
        adapter.post_api_request_hook(api_request_id="req-B", usage={"prompt_tokens": 10, "completion_tokens": 5}, model="m-chat")

    ta, tb = threading.Thread(target=run_a), threading.Thread(target=run_b)
    ta.start(); tb.start(); ta.join(); tb.join()
    router._sync_cb = real_cb
    return capture.calls


def main():
    tmp = build()
    try:
        print("=== PHASE 2.2 / PHASE 3 CONCURRENCY ATTRIBUTION ===")
        print("State under test: adapter._decisions keyed by Hermes correlation id\n")

        ctrl = run_sequential()
        print("[control] sequential:", ctrl)
        ctrl_ok = (ctrl["a_provider"] == "alpha" and ctrl["b_provider"] == "beta"
                   and ctrl["alpha_delta"] == 1 and ctrl["beta_delta"] == 1 and ctrl["hermes_delta"] == 0)
        print("  ->", "OK (alpha=1, beta=1, hermes=0)" if ctrl_ok else "UNEXPECTED")

        rep = run_interleaved()
        print("[interleave] single-threaded:", rep)
        # With per-request keying: A credited to alpha (A_alpha=1), B to beta (B_beta=1).
        fixed_interleave = (rep["A_alpha"] == 1 and rep["A_beta"] == 0 and rep["A_hermes"] == 0
                            and rep["B_beta"] == 1 and rep["B_hermes"] == 0)
        print("  expected: A->alpha, B->beta, hermes untouched")
        print("  CORRECT:", fixed_interleave)

        calls = run_threaded()
        print("[threaded] interleave calls:", calls)
        fixed_threaded = (len(calls) >= 2 and calls[0] == ("success", "alpha")
                          and calls[1] == ("success", "beta"))
        print("  CORRECT:", fixed_threaded)

        iters = 40
        corr = 0
        for _ in range(iters):
            adapter._decisions = {}
            adapter._last_decision = None
            c = run_threaded()
            if not (len(c) >= 2 and c[0] == ("success", "alpha") and c[1] == ("success", "beta")):
                corr += 1
        print(f"[stress] {corr}/{iters} threaded runs corrupted attribution")

        fixed = fixed_interleave and fixed_threaded and corr == 0
        print("\nRESULT:", "FIXED (PASS)" if fixed else "STILL BROKEN (FAIL)")
        return 0 if fixed else 1
    finally:
        import hermes_routing.config as cfgmod
        adapter._plugin = None
        adapter._router = None
        adapter._decisions = {}
        adapter._last_decision = None
        cfgmod._config = None
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

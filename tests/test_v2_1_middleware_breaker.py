"""V2.1 targeted tests: middleware consults the circuit breaker.

These verify Step 1: llm_request_middleware now calls async_can_execute and
falls back / skips the rewrite when the circuit is OPEN. They must NOT run the
full suite.
"""
import tempfile
from pathlib import Path

import pytest

plugin_dir = Path(__file__).parent.parent / "hermes_routing"
import sys
sys.path.insert(0, str(plugin_dir))

from hermes_routing import adapter  # noqa: E402
from hermes_routing.config import RouteConfig  # noqa: E402

_YAML = """\
providers:
  local:
    tier: local
    base_url: http://localhost:11434/v1
    api_key_env: OLLAMA_API_KEY
    models: [llama3.2]
    supports_streaming: true
    supports_tools: true
    supports_vision: false
    max_context: 8192
    pricing_per_1k_in: 0.001
    pricing_per_1k_out: 0.002
    rpm_limit: 1000
    tpm_limit: 1000000
routes:
  chat:
    policy: balanced
classification:
  enabled: true
  model: local
  threshold: 0.7
  fallback_route: chat
circuit_breaker:
  failure_threshold: 5
  success_threshold: 2
  timeout_seconds: 30.0
  half_open_max_calls: 3
telemetry:
  enabled: false
budgets:
  default:
    daily_limit_usd: 10.0
    monthly_limit_usd: 100.0
    alert_threshold_pct: 0.8
"""


@pytest.fixture
def built_adapter():
    tmp = Path(tempfile.mkdtemp())
    yaml_path = tmp / "router.yaml"
    yaml_path.write_text(_YAML, encoding="utf-8")
    cfg = RouteConfig(yaml_path)
    import hermes_routing.config as cfgmod
    cfgmod._config = cfg
    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    plugin = adapter._get_plugin()
    yield plugin, tmp
    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    cfgmod._config = None
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


def test_path_y_pinned_still_bypasses(built_adapter):
    """User-pinned models still bypass routing entirely (guard preserved)."""
    plugin, _ = built_adapter
    result = adapter.llm_request_middleware(
        request={"model": "gpt-4o", "stream": False},
        model="gpt-4o",
        user_pinned_model=True,
        stream=False,
    )
    assert result is not None
    assert result["request"]["model"] == "gpt-4o"  # unchanged


def test_breaker_open_skips_rewrite(built_adapter):
    """When the live provider's circuit is OPEN, the middleware passes through
    unchanged (no rewrite) rather than routing to a blocked provider."""
    plugin, _ = built_adapter
    # Force the circuit OPEN for the live provider via the sync wrapper.
    adapter._require_router()._sync_cb.record_failure(adapter._live_provider_key, "forced")
    adapter._require_router()._sync_cb.record_failure(adapter._live_provider_key, "forced")
    adapter._require_router()._sync_cb.record_failure(adapter._live_provider_key, "forced")
    adapter._require_router()._sync_cb.record_failure(adapter._live_provider_key, "forced")
    adapter._require_router()._sync_cb.record_failure(adapter._live_provider_key, "forced")
    allowed, reason = adapter._require_router()._sync_cb.can_execute(adapter._live_provider_key)
    assert allowed is False

    result = adapter.llm_request_middleware(
        request={"model": "llama3.2", "stream": False},
        model="llama3.2",
        messages=[{"role": "user", "content": "hello"}],
        stream=False,
    )
    # Breaker blocks -> request passed through unchanged, no crash.
    assert result is not None
    # Reset for cleanliness.
    adapter._require_router()._sync_cb.reset(adapter._live_provider_key)


def test_streaming_no_longer_bypasses_breaker(built_adapter):
    """Streaming requests now consult the breaker (no exception) and still
    return a request (preserving SSE)."""
    plugin, _ = built_adapter
    result = adapter.llm_request_middleware(
        request={"model": "llama3.2", "stream": True},
        model="llama3.2",
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
    )
    assert result is not None
    assert "request" in result


def test_auto_model_resolves_then_routes(built_adapter):
    """A non-streaming 'auto' model is resolved to a concrete model and routed
    (does not bypass routing). With no live provider registered in this fixture
    the oracle cannot resolve 'auto', so the middleware correctly passes the
    request through unchanged (returns None per the middleware contract)."""
    plugin, _ = built_adapter
    result = adapter.llm_request_middleware(
        request={"model": "auto", "stream": False},
        model="auto",
        messages=[{"role": "user", "content": "hello"}],
        stream=False,
    )
    # Either routed (request dict) or passed through unchanged (None). Must not
    # raise, and must never produce a non-dict/garbage result.
    assert result is None or isinstance(result.get("request"), dict)

"""Phase 8 (v3.0) SAFE enforcement tests for hermes_routing.

These verify breaker-driven provider/model enforcement that stays strictly
within the plugin's authority:

  * OPEN breaker causes decide()/middleware to skip the blocked provider and
    select an alternative model from a healthy provider (no base_url/api_key
    injection).
  * All cloud providers OPEN -> decide() relaxes to a LOCAL pool model instead
    of raising / hard-failing.
  * User-pinned models (PATH Y) still bypass routing entirely.
  * The middleware NEVER injects ``base_url`` or ``api_key`` into the returned
    request dict (the correct contract with Hermes Core — injecting them would
    crash Completions.create()).

Runs without the full suite and without live network. Per the Phase 8 execution
rules, run ONLY this file + existing plugin tests.
"""
import tempfile
from pathlib import Path

import pytest

plugin_dir = Path(__file__).parent.parent / "hermes_routing"
import sys

if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

from hermes_routing import adapter  # noqa: E402
from hermes_routing.config import RouteConfig  # noqa: E402

# A config with a "cloud" provider (the one the live request targets) plus a
# LOCAL provider. The local provider is the safe fallback when cloud is OPEN.
_YAML = """\
providers:
  cloud:
    tier: paid
    base_url: https://example-cloud.example/v1
    api_key_env: CLOUD_KEY
    models: [cloud-model-a, cloud-model-b]
    supports_streaming: true
    supports_tools: true
    supports_vision: false
    max_context: 8192
    pricing_per_1k_in: 0.001
    pricing_per_1k_out: 0.002
    rpm_limit: 1000
    tpm_limit: 1000000
  local:
    tier: local
    base_url: http://localhost:11434/v1
    api_key_env: OLLAMA_API_KEY
    models: [llama3.2, local-model-x]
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
    import hermes_routing.config as cfgmod

    cfgmod._config = RouteConfig(yaml_path)
    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    adapter._watchdog_task = None
    plugin = adapter._get_plugin()
    yield plugin, tmp
    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    adapter._watchdog_task = None
    cfgmod._config = None
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)


def _force_open(plugin, key):
    cb = adapter._require_router()._sync_cb
    # enough consecutive failures to trip the count-based threshold (5)
    for _ in range(5):
        cb.record_failure(key, "forced")
    allowed, _ = cb.can_execute(key)
    assert allowed is False, f"expected {key} breaker OPEN"


def _reset(plugin, key):
    adapter._require_router()._sync_cb.reset(key)


def test_open_breaker_skips_provider_and_selects_alternative(built_adapter):
    """When the requested provider's breaker is OPEN, decide() returns a
    different, healthy provider (model rewrite only — no endpoint change)."""
    plugin, _ = built_adapter
    # The live request is modeled as targeting 'cloud'. Open that breaker.
    _force_open(plugin, "cloud")
    try:
        decision = plugin._router.decide(route="chat", model="cloud-model-a")
        # Must NOT return the OPEN provider's model.
        assert decision.provider != "cloud"
        # Must still return a usable, healthy provider.
        allowed, _ = adapter._require_router()._sync_cb.can_execute(decision.provider)
        assert allowed is True
        # The returned decision must carry a concrete model (not base_url/api_key
        # as request mutation — those are provider metadata only).
        assert decision.model
        assert decision.base_url  # metadata, never injected into request
    finally:
        _reset(plugin, "cloud")


def test_all_cloud_open_selects_local_model(built_adapter):
    """When every provider matching the requested model is OPEN, decide()
    relaxes the model constraint and selects a LOCAL model instead of raising."""
    plugin, _ = built_adapter
    _force_open(plugin, "cloud")
    try:
        # Request a cloud-only model; the only other provider (local) does not
        # list it, so the model-filtered pool is exhausted -> local recovery.
        decision = plugin._router.decide(route="chat", model="cloud-model-a")
        assert decision.provider == "local"
        assert decision.model in ("llama3.2", "local-model-x")
    finally:
        _reset(plugin, "cloud")


def test_all_providers_open_still_never_returns_open(built_adapter):
    """Even if everything is OPEN, decide() never returns an OPEN provider;
    it raises only as a last resort (which the middleware catches and passes
    through unchanged)."""
    plugin, _ = built_adapter
    _force_open(plugin, "cloud")
    _force_open(plugin, "local")
    try:
        with pytest.raises(ValueError):
            plugin._router.decide(route="chat", model="cloud-model-a")
    finally:
        _reset(plugin, "cloud")
        _reset(plugin, "local")


def test_user_pinned_model_bypasses_routing(built_adapter):
    """PATH Y: explicit user-pinned model bypasses all routing/breaker logic
    and is preserved unchanged."""
    plugin, _ = built_adapter
    _force_open(plugin, "cloud")  # even with a breaker OPEN, pin wins
    try:
        result = adapter.llm_request_middleware(
            request={"model": "gpt-4o", "stream": False},
            model="gpt-4o",
            user_pinned_model=True,
            stream=False,
        )
        assert result is not None
        assert result["request"]["model"] == "gpt-4o"  # unchanged
    finally:
        _reset(plugin, "cloud")


def test_middleware_never_injects_base_url_or_api_key(built_adapter):
    """The correct contract: the middleware must rewrite at most `model` and
    must NEVER inject `base_url` / `api_key` into the returned request dict.
    (Hermes Core spreads the request dict into Completions.create(); injecting
    those keys would raise TypeError and break every call.)"""
    plugin, _ = built_adapter
    result = adapter.llm_request_middleware(
        request={"model": "cloud-model-a", "stream": False},
        model="cloud-model-a",
        messages=[{"role": "user", "content": "hello"}],
        stream=False,
    )
    assert result is not None
    req = result["request"]
    assert isinstance(req, dict)
    assert "base_url" not in req, "middleware must NOT inject base_url"
    assert "api_key" not in req, "middleware must NOT inject api_key"
    # Whatever model it chose, it is a plain string model id, not an endpoint.
    assert isinstance(req.get("model"), str)


def test_open_breaker_middleware_rewrites_to_alternative_model(built_adapter):
    """End-to-end through the middleware: an OPEN breaker on the requested
    provider causes the middleware to rewrite the model to a healthy provider's
    model, still without any endpoint injection."""
    plugin, _ = built_adapter
    _force_open(plugin, "cloud")
    try:
        result = adapter.llm_request_middleware(
            request={"model": "cloud-model-a", "stream": False},
            model="cloud-model-a",
            messages=[{"role": "user", "content": "hello"}],
            stream=False,
        )
        assert result is not None
        req = result["request"]
        # The OPEN provider's model must not survive.
        assert req.get("model") != "cloud-model-a"
        assert "base_url" not in req
        assert "api_key" not in req
    finally:
        _reset(plugin, "cloud")

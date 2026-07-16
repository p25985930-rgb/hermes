"""Phase 20 — Strategic Routing Flags & Privacy Enforcement.

Tests for the v4.2.0 OpenRouter optimization suffixes (`:nitro` / `:floor`)
and the `data_collection: "deny"` privacy flag injected into the outgoing
request payload by the adapter middleware.

These exercise the REAL adapter middleware against a temp config (mirroring
tests/test_adapter_steps.py) plus the pure helper functions, so we verify the
actual code paths the Hermes runtime triggers.

Four required behaviours:
  1. `:nitro` is appended for fast routes (chat/conversation/code/...).
  2. `:floor` is appended for cheap routes (reasoning/embedding).
  3. Local models (loopback base_url) do NOT get any suffix.
  4. `data_collection: "deny"` is present in the outgoing payload for
     OpenRouter targets.
"""
import sys
import tempfile
from pathlib import Path

import pytest

plugin_dir = Path(__file__).parent.parent / "hermes_routing"
sys.path.insert(0, str(plugin_dir))

from hermes_routing import adapter  # noqa: E402
from hermes_routing.config import RouteConfig  # noqa: E402

# Config with a real OpenRouter provider so `decide()` returns an
# OpenRouter-targeted Decision (base_url contains openrouter.ai).
_YAML = """\
providers:
  openrouter:
    tier: paid
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
    models: ["opencode-zen/hy3-free", "opencode-zen/north-mini-code-free"]
    supports_streaming: true
    supports_tools: true
    supports_vision: false
    max_context: 200000
    pricing_per_1k_in: 0.0
    pricing_per_1k_out: 0.0
    rpm_limit: 100
    tpm_limit: 200000
  local:
    tier: local
    base_url: http://127.0.0.1:8080/v1
    api_key_env: HERMES_LOCAL_KEY
    models: ["local-model"]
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
  embedding:
    policy: cheapest
classification:
  enabled: true
  model: local
  threshold: 0.7
  fallback_route: chat
provider_policy:
  data_collection: "deny"
  allow_fallbacks: true
  sort_default: "throughput"
model_optimization:
  enabled: true
  nitro_suffix: ":nitro"
  floor_suffix: ":floor"
  route_optimization:
    chat: "nitro"
    code: "nitro"
    reasoning: "floor"
    embedding: "floor"
    local: ""
    default: "nitro"
  openrouter_base_url_tokens: ["openrouter.ai", "openrouter.com"]
  local_base_url_tokens: ["127.0.0.1", "localhost", "0.0.0.0", "::1"]
  treat_slash_model_as_openrouter: true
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
    daily_limit_usd: 10.0
    monthly_limit_usd: 100.0
    alert_threshold_pct: 0.8
  code:
    daily_limit_usd: 20.0
    monthly_limit_usd: 200.0
    alert_threshold_pct: 0.8
  reasoning:
    daily_limit_usd: 30.0
    monthly_limit_usd: 300.0
    alert_threshold_pct: 0.8
  embedding:
    daily_limit_usd: 2.0
    monthly_limit_usd: 20.0
    alert_threshold_pct: 0.8
  default:
    daily_limit_usd: 10.0
    monthly_limit_usd: 100.0
    alert_threshold_pct: 0.8
"""


@pytest.fixture
def built_adapter():
    """Build a real adapter plugin against a temp OpenRouter config."""
    tmp = Path(tempfile.mkdtemp())
    yaml_path = tmp / "router.yaml"
    yaml_path.write_text(_YAML, encoding="utf-8")

    cfg = RouteConfig(yaml_path)
    cfg.replace_raw("telemetry", "db_path", str(tmp / "telemetry.db"))
    import hermes_routing.config as cfgmod
    cfgmod._config = cfg

    # Register the live provider as an OpenRouter target so `decide()` returns
    # an OpenRouter base_url (deterministic suffix/privacy application).
    import os
    os.environ["HERMES_ROUTING_LIVE_BASE_URL"] = "https://openrouter.ai/api/v1"
    os.environ["HERMES_ROUTING_LIVE_MODEL"] = "opencode-zen/hy3-free"

    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    plugin = adapter._get_plugin()

    yield plugin, tmp

    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    cfgmod._config = None
    os.environ.pop("HERMES_ROUTING_LIVE_BASE_URL", None)
    os.environ.pop("HERMES_ROUTING_LIVE_MODEL", None)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


# ── Pure helper tests (deterministic, no plugin init) ──────────────────────

class TestIsOpenRouterTarget:
    def test_openrouter_base_url_detected(self):
        mo = {
            "openrouter_base_url_tokens": ["openrouter.ai"],
            "local_base_url_tokens": ["127.0.0.1", "localhost"],
            "treat_slash_model_as_openrouter": True,
        }
        assert adapter._is_openrouter_target(
            "opencode-zen/hy3-free", "https://openrouter.ai/api/v1", mo
        )

    def test_local_base_url_excluded(self):
        mo = {
            "openrouter_base_url_tokens": ["openrouter.ai"],
            "local_base_url_tokens": ["127.0.0.1", "localhost"],
            "treat_slash_model_as_openrouter": True,
        }
        # Even with a slash-model, a loopback base_url is NOT OpenRouter.
        assert not adapter._is_openrouter_target(
            "opencode-zen/hy3-free", "http://127.0.0.1:8080/v1", mo
        )

    def test_slash_model_treated_as_openrouter(self):
        mo = {
            "openrouter_base_url_tokens": ["openrouter.ai"],
            "local_base_url_tokens": ["127.0.0.1", "localhost"],
            "treat_slash_model_as_openrouter": True,
        }
        # No openrouter base_url, but owner/model slug + flag => OpenRouter.
        assert adapter._is_openrouter_target("opencode-zen/hy3-free", "", mo)

    def test_plain_model_not_openrouter(self):
        mo = {
            "openrouter_base_url_tokens": ["openrouter.ai"],
            "local_base_url_tokens": ["127.0.0.1", "localhost"],
            "treat_slash_model_as_openrouter": True,
        }
        assert not adapter._is_openrouter_target("gpt-4o", "", mo)


# ── Middleware integration tests ────────────────────────────────────────────

class TestNitroSuffixFastRoute:
    def test_chat_gets_nitro(self, built_adapter):
        plugin, _ = built_adapter
        result = adapter.llm_request_middleware(
            request={"model": "opencode-zen/hy3-free"},
            model="opencode-zen/hy3-free",
            messages=[{"role": "user", "content": "Hello, how are you today?"}],
            tools=None,
            stream=False,
        )
        assert result is not None
        assert result["request"]["model"].endswith(":nitro"), result["request"]["model"]
        # Privacy flag present on OpenRouter target.
        assert result["request"].get("data_collection") == "deny"
        assert result["request"].get("provider", {}).get("data_collection") == "deny"

    def test_code_gets_nitro(self, built_adapter):
        plugin, _ = built_adapter
        result = adapter.llm_request_middleware(
            request={"model": "opencode-zen/north-mini-code-free"},
            model="opencode-zen/north-mini-code-free",
            messages=[{"role": "user", "content": "Write a Python function to sort a list"}],
            tools=None,
            stream=False,
        )
        assert result is not None
        assert result["request"]["model"].endswith(":nitro"), result["request"]["model"]


class TestFloorSuffixCheapRoute:
    def test_reasoning_gets_floor(self, built_adapter):
        plugin, _ = built_adapter
        result = adapter.llm_request_middleware(
            request={"model": "opencode-zen/hy3-free"},
            model="opencode-zen/hy3-free",
            messages=[{"role": "user", "content": "Think step by step: why is the sky blue?"}],
            tools=None,
            stream=False,
        )
        assert result is not None
        assert result["request"]["model"].endswith(":floor"), result["request"]["model"]

    def test_embedding_gets_floor(self, built_adapter):
        plugin, _ = built_adapter
        # Force the route via a message that classifies to embedding is hard;
        # instead drive the helper directly with a reasoning/embedding mapping.
        mo = adapter._plugin._config.model_optimization()
        req = {"model": "opencode-zen/hy3-free"}
        # Build a fake Decision-like object with a base_url (OpenRouter).
        class _D:
            base_url = "https://openrouter.ai/api/v1"
            auto_route = False
        out = adapter._apply_routing_flags(req, "embedding", _D())
        assert out["model"].endswith(":floor"), out["model"]


class TestLocalModelsExcluded:
    def test_local_model_no_suffix(self, built_adapter):
        plugin, _ = built_adapter
        result = adapter.llm_request_middleware(
            request={"model": "local-model"},
            model="local-model",
            messages=[{"role": "user", "content": "Hello"}],
            tools=None,
            stream=False,
        )
        assert result is not None
        # Local model: no optimization suffix and no data_collection annotation.
        assert not result["request"]["model"].endswith(":nitro")
        assert not result["request"]["model"].endswith(":floor")
        assert "data_collection" not in result["request"]
        assert "provider" not in result["request"]

    def test_local_base_url_explicitly_excluded(self, built_adapter):
        mo = adapter._plugin._config.model_optimization()
        req = {"model": "opencode-zen/hy3-free"}
        class _D:
            base_url = "http://127.0.0.1:8080/v1"
            auto_route = False
        out = adapter._apply_routing_flags(req, "chat", _D())
        assert not out["model"].endswith(":nitro")
        assert "data_collection" not in out


class TestPrivacyFlagPresent:
    def test_data_collection_deny_in_payload(self, built_adapter):
        plugin, _ = built_adapter
        result = adapter.llm_request_middleware(
            request={"model": "opencode-zen/hy3-free"},
            model="opencode-zen/hy3-free",
            messages=[{"role": "user", "content": "Summarize this text for me"}],
            tools=None,
            stream=False,
        )
        assert result is not None
        req = result["request"]
        assert req.get("data_collection") == "deny", req
        assert isinstance(req.get("provider"), dict)
        assert req["provider"].get("data_collection") == "deny", req["provider"]

    def test_suffix_not_double_applied(self, built_adapter):
        plugin, _ = built_adapter
        # Pre-suffixed model should not gain a second suffix.
        mo = adapter._plugin._config.model_optimization()
        req = {"model": "opencode-zen/hy3-free:nitro"}
        class _D:
            base_url = "https://openrouter.ai/api/v1"
            auto_route = False
        out = adapter._apply_routing_flags(req, "chat", _D())
        assert out["model"] == "opencode-zen/hy3-free:nitro", out["model"]

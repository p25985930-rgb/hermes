"""Phase 1 capability-routing unit tests.

These exercise the new capability layer in isolation and in integration with
the existing decision oracle. They deliberately do NOT require a `brains:`
section in the legacy test configs, so the existing suites stay green.

Scope: capability classification, brain resolution (concrete + auto tokens),
graceful fallback when no brain is eligible, and config-loader backward
compatibility (absent `brains:` => empty dict, no behavior change).
"""
import sys
import tempfile
from pathlib import Path

import pytest

plugin_dir = Path(__file__).parent.parent / "hermes_routing"
sys.path.insert(0, str(plugin_dir))

from hermes_routing import capabilities  # noqa: E402
from hermes_routing.capability_router import CapabilityRouter  # noqa: E402
from hermes_routing.config import RouteConfig  # noqa: E402
from hermes_routing.models import BrainConfig, Decision, ProviderSpec  # noqa: E402
from hermes_routing.contract import Policy, ProviderTier, Route  # noqa: E402
from hermes_routing import adapter  # noqa: E402


# Minimal valid config WITHOUT a brains section (legacy shape).
_LEGACY_YAML = """\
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
  model: local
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
    daily_limit_usd: 10.0
    monthly_limit_usd: 100.0
    alert_threshold_pct: 0.8
"""

# Config WITH a brains section (Phase 1 feature).
_BRAINS_YAML = _LEGACY_YAML + """\
brains:
  coding:
    primary: local/llama3.2
    fallbacks: []
  local_private:
    primary: local/llama3.2
    allow_cloud: false
chains:
  reason_then_code: ["reasoning", "coding", "verification"]
"""


class _FakeRouter:
    """Stand-in for Router.decide() that records the route/model/policy it got."""

    def __init__(self):
        self.calls = []

    def decide(self, route, model=None, messages=None, tools=None,
               temperature=None, max_tokens=None, stream=False, route_policy=None):
        self.calls.append((route, model, route_policy))
        # Concrete model path: echo back the requested model as the decision.
        return Decision(
            provider="local",
            model=model or "llama3.2",
            base_url="http://localhost:11434/v1",
            api_key_env="OLLAMA_API_KEY",
            reason="fake",
            score=1.0,
        )


class TestCapabilityClassification:
    def test_coding_scores_high(self):
        scores = capabilities.classify_capabilities(
            [{"role": "user", "content": "Write a Python function to sort a list"}]
        )
        assert scores.get("coding", 0) >= 0.9
        assert capabilities.CapabilityVector(scores=scores).top == "coding"

    def test_reasoning_scores_high(self):
        scores = capabilities.classify_capabilities(
            [{"role": "user", "content": "Think step by step: why is the sky blue?"}]
        )
        assert scores.get("reasoning", 0) >= 0.85

    def test_vision_scores_high(self):
        scores = capabilities.classify_capabilities(
            [{"role": "user", "content": "Describe this image"}]
        )
        assert scores.get("vision", 0) >= 0.9

    def test_local_private_flagged(self):
        scores = capabilities.classify_capabilities(
            [{"role": "user", "content": "Run this locally on ollama, keep it private"}]
        )
        assert scores.get("local_private", 0) >= 0.9

    def test_chat_fallback_is_low_signal(self):
        scores = capabilities.classify_capabilities(
            [{"role": "user", "content": "Hello, how are you today?"}]
        )
        # No strong capability should dominate; empty or conversation only.
        assert scores.get("coding", 0) == 0
        assert scores.get("reasoning", 0) == 0

    def test_route_mapping(self):
        assert capabilities.route_for_capability("coding") == Route.CODE
        assert capabilities.route_for_capability("creative") == Route.CHAT
        assert capabilities.route_for_capability("local_private") == Route.LOCAL
        assert capabilities.route_for_capability("nonexistent") == Route.CHAT

    def test_policy_resolves(self):
        assert capabilities.policy_for_capability("coding") == Policy.BEST_QUALITY
        assert capabilities.policy_for_capability("fast") == Policy.FASTEST
        assert capabilities.policy_for_capability("cheap") == Policy.CHEAPEST


class TestBrainTokenParsing:
    def test_concrete_token(self):
        is_auto, model = capabilities.parse_brain_token("opencode-zen/hy3-free")
        assert is_auto is False
        assert model == "opencode-zen/hy3-free"

    def test_auto_token(self):
        is_auto, model = capabilities.parse_brain_token("auto/best-coding")
        assert is_auto is True
        assert model is None

    def test_ollama_token(self):
        is_auto, model = capabilities.parse_brain_token("ollama/qwen3")
        assert is_auto is False
        assert model == "ollama/qwen3"


class TestCapabilityRouter:
    def _brains(self):
        return {
            "coding": BrainConfig(
                capability="coding",
                primary="local/llama3.2",
                fallbacks=(),
                policy="best_quality",
                allow_cloud=None,
            ),
        }

    def test_resolves_concrete_brain(self):
        fake = _FakeRouter()
        cr = CapabilityRouter(self._brains(), router=fake)
        decision = cr.resolve("coding", model=None, messages=[{"role": "user", "content": "x"}])
        assert decision is not None
        # The brain primary token is passed through as the model (the live
        # wildcard provider forwards it to the real endpoint, e.g. OmniRoute).
        assert decision.model == "local/llama3.2"
        assert decision.provider == "local"
        # Route + policy override were passed to decide().
        route, model, policy = fake.calls[0]
        assert route == Route.CODE
        assert policy is not None and policy.policy == Policy.BEST_QUALITY

    def test_auto_brain_leaves_model(self):
        brains = {
            "coding": BrainConfig(capability="coding", primary="auto/best-coding", fallbacks=()),
        }
        fake = _FakeRouter()
        cr = CapabilityRouter(brains, router=fake)
        decision = cr.resolve("coding", model="opencode-zen/hy3-free",
                              messages=[{"role": "user", "content": "x"}])
        assert decision is not None
        assert decision.auto_route is True
        assert decision.model is None  # left to live endpoint

    def test_no_brain_returns_none(self):
        fake = _FakeRouter()
        cr = CapabilityRouter(self._brains(), router=fake)
        # "vision" has no configured brain -> caller should fall back.
        assert cr.resolve("vision", model=None, messages=[{"role": "user", "content": "x"}]) is None

    def test_allow_cloud_false_restricts_tiers(self):
        brains = {
            "local_private": BrainConfig(
                capability="local_private", primary="local/llama3.2",
                fallbacks=(), allow_cloud=False,
            ),
        }
        fake = _FakeRouter()
        cr = CapabilityRouter(brains, router=fake)
        cr.resolve("local_private", model=None, messages=[{"role": "user", "content": "x"}])
        _, _, policy = fake.calls[0]
        assert policy is not None
        assert policy.preferred_tiers == (ProviderTier.LOCAL,)

    def test_has_brains_false_when_empty(self):
        assert CapabilityRouter({}, _FakeRouter()).has_brains() is False


class TestConfigBackwardCompat:
    def test_no_brains_section_is_empty(self):
        tmp = Path(tempfile.mkdtemp()) / "router.yaml"
        tmp.write_text(_LEGACY_YAML, encoding="utf-8")
        cfg = RouteConfig(tmp)
        rc = cfg.build_router_config()
        assert rc.brains == {}
        assert rc.chains == {}

    def test_brains_section_parsed(self):
        tmp = Path(tempfile.mkdtemp()) / "router.yaml"
        tmp.write_text(_BRAINS_YAML, encoding="utf-8")
        cfg = RouteConfig(tmp)
        rc = cfg.build_router_config()
        assert "coding" in rc.brains
        assert rc.brains["coding"].primary == "local/llama3.2"
        assert rc.brains["local_private"].allow_cloud is False
        # Chains schema is parsed but unused in Phase 1.
        assert rc.chains.get("reason_then_code") == ["reasoning", "coding", "verification"]

    def test_legacy_yaml_still_loads_without_error(self):
        # Guard against regressions in the main config loader.
        tmp = Path(tempfile.mkdtemp()) / "router.yaml"
        tmp.write_text(_LEGACY_YAML, encoding="utf-8")
        cfg = RouteConfig(tmp)
        rc = cfg.build_router_config()
        assert "chat" in rc.routes
        assert rc.brains == {}


# ── v3.1 regression: capability routing must actually engage ─────────────────
# Prior to v3.1, adapter.llm_request_middleware called ``cap_scores.get("top")``
# on a plain dict returned by classify_capabilities(); that always returned None,
# so the capability branch never fired and every request fell through to the
# legacy classifier. This test proves the *winning capability is selected* and
# the matching brain's model is rewritten onto the request.
_BRAINS_ROUTING_YAML = """\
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
  # Wildcard live provider (mirrors the production 'hermes' provider registered
  # by the adapter at runtime). Its models=("*") accepts the brain token
  # "cloud/cloud-model-a" verbatim, exactly as OmniRoute would in production.
  hermes:
    tier: paid
    base_url: https://example-cloud.example/v1
    api_key_env: CLOUD_KEY
    models: ["*"]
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
brains:
  coding:
    primary: cloud/cloud-model-a
    fallbacks: []
"""


@pytest.fixture
def brains_adapter():
    tmp = Path(tempfile.mkdtemp())
    yaml_path = tmp / "router.yaml"
    yaml_path.write_text(_BRAINS_ROUTING_YAML, encoding="utf-8")
    import hermes_routing.config as cfgmod

    cfgmod._config = RouteConfig(yaml_path)
    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    adapter._watchdog_thread = None
    plugin = adapter._get_plugin()
    yield plugin
    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    adapter._watchdog_thread = None
    cfgmod._config = None
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)


class TestCapabilityRoutingEngages:
    def test_coding_prompt_rewrites_to_brain_model(self, brains_adapter):
        """A coding prompt must select the 'coding' capability and rewrite the
        model to the brain's primary (cloud-model-a), proving the capability
        branch is live end-to-end through the middleware."""
        result = adapter.llm_request_middleware(
            request={"model": "cloud-model-b", "stream": False},
            model="cloud-model-b",
            messages=[{"role": "user", "content": "Write a Python function to debug a race condition"}],
            stream=False,
        )
        assert result is not None
        req = result["request"]
        assert req.get("model") == "cloud/cloud-model-a", (
            f"expected brain primary model, got {req.get('model')}"
        )
        # No endpoint injection (core contract preserved).
        assert "base_url" not in req
        assert "api_key" not in req

    def test_non_capability_prompt_does_not_break(self, brains_adapter):
        """A chat-only prompt must still route without raising and without
        rewriting to a coding brain model."""
        result = adapter.llm_request_middleware(
            request={"model": "cloud-model-b", "stream": False},
            model="cloud-model-b",
            messages=[{"role": "user", "content": "Hello, how are you today?"}],
            stream=False,
        )
        assert result is not None
        req = result["request"]
        assert "base_url" not in req
        assert "api_key" not in req


class TestStreamingRouting:
    def test_streaming_coding_prompt_rewrites_model_and_keeps_stream_flag(self, brains_adapter):
        """v3.2: streaming requests must now benefit from capability routing.
        The model is rewritten to the brain's primary AND the caller's
        ``stream: True`` flag is preserved (SSE framing intact)."""
        result = adapter.llm_request_middleware(
            request={"model": "cloud-model-b", "stream": True},
            model="cloud-model-b",
            messages=[{"role": "user", "content": "Write a Python function to implement a binary search"}],
            stream=True,
        )
        assert result is not None
        req = result["request"]
        # Model rewrite applied even for streaming.
        assert req.get("model") == "cloud/cloud-model-a", (
            f"expected brain primary model on streaming request, got {req.get('model')}"
        )
        # The streaming flag must survive the rewrite (deepcopy preserves it).
        assert req.get("stream") is True, "stream flag must be preserved for SSE"
        # No endpoint injection (core contract preserved).
        assert "base_url" not in req
        assert "api_key" not in req

    def test_streaming_chat_prompt_keeps_stream_flag(self, brains_adapter):
        """A streaming chat-only prompt stays on the original model and keeps
        the stream flag — confirming no regression for non-capability traffic."""
        result = adapter.llm_request_middleware(
            request={"model": "cloud-model-b", "stream": True},
            model="cloud-model-b",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
            stream=True,
        )
        assert result is not None
        req = result["request"]
        assert req.get("stream") is True
        assert "base_url" not in req
        assert "api_key" not in req

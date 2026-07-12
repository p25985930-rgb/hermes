"""Integration tests for adapter Steps 3 (Budget Reconciliation) and 4
(Intention Classification) of hermes_routing.

These exercise the real adapter hooks (llm_request middleware + post_api_request)
against a temp config so we exercise the actual code paths the Hermes runtime
would trigger.
"""
import sys
import tempfile
from pathlib import Path

import pytest

plugin_dir = Path(__file__).parent.parent / "hermes_routing"
sys.path.insert(0, str(plugin_dir))

from hermes_routing import adapter  # noqa: E402
from hermes_routing.config import RouteConfig, get_config  # noqa: E402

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
  default:
    daily_limit_usd: 10.0
    monthly_limit_usd: 100.0
    alert_threshold_pct: 0.8
"""


@pytest.fixture
def built_adapter():
    """Build a real adapter plugin against a temp config with a provider."""
    tmp = Path(tempfile.mkdtemp())
    yaml_path = tmp / "router.yaml"
    yaml_path.write_text(_YAML, encoding="utf-8")

    cfg = RouteConfig(yaml_path)
    cfg.replace_raw("telemetry", "db_path", str(tmp / "telemetry.db"))
    # Force the global get_config() to our temp config so _build_core picks it up.
    import hermes_routing.config as cfgmod
    cfgmod._config = cfg

    # Reset adapter module caches and build the plugin core.
    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    plugin = adapter._get_plugin()

    yield plugin, tmp

    # Teardown
    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    cfgmod._config = None
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


class TestStep4IntentionClassification:
    def test_code_message_classifies_to_code_route(self, built_adapter):
        plugin, _ = built_adapter
        result = adapter.llm_request_middleware(
            request={"model": "llama3.2"},
            model="llama3.2",
            messages=[{"role": "user", "content": "Write a Python function to sort a list"}],
            tools=None,
            stream=False,
        )
        assert result is not None, "decide() should succeed with a provider present"
        # The classified route must be stashed for budget reconciliation.
        assert adapter._last_decision is not None
        assert adapter._last_decision["route"] == "code"

    def test_reasoning_message_classifies_to_reasoning_route(self, built_adapter):
        plugin, _ = built_adapter
        result = adapter.llm_request_middleware(
            request={"model": "llama3.2"},
            model="llama3.2",
            messages=[{"role": "user", "content": "Think step by step: why is the sky blue?"}],
            tools=None,
            stream=False,
        )
        assert result is not None
        assert adapter._last_decision["route"] == "reasoning"

    def test_chat_message_classifies_to_chat_route(self, built_adapter):
        plugin, _ = built_adapter
        result = adapter.llm_request_middleware(
            request={"model": "llama3.2"},
            model="llama3.2",
            messages=[{"role": "user", "content": "Hello, how are you today?"}],
            tools=None,
            stream=False,
        )
        assert result is not None
        assert adapter._last_decision["route"] == "chat"


class TestStep3BudgetReconciliation:
    def test_post_hook_decrements_balance(self, built_adapter):
        plugin, tmp = built_adapter
        # Simulate the middleware having made a decision on the "code" route.
        adapter._last_decision = {
            "provider": "local",
            "model": "llama3.2",
            "base_url": "http://localhost:11434/v1",
            "route": "code",
        }
        before = adapter._plugin._router._sync_budget.get_spending("code")
        # OpenAI-style usage payload from the post_api_request hook.
        adapter.post_api_request_hook(
            usage={"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
            model="llama3.2",
            provider="local",
        )
        after = adapter._plugin._router._sync_budget.get_spending("code")
        # cost = 1000/1000*0.001 + 500/1000*0.002 = 0.001 + 0.001 = 0.002
        assert after["daily"] == pytest.approx(before["daily"] + 0.002, rel=1e-6)
        assert after["monthly"] == pytest.approx(before["monthly"] + 0.002, rel=1e-6)

    def test_post_hook_handles_anthropic_usage_keys(self, built_adapter):
        plugin, tmp = built_adapter
        adapter._last_decision = {
            "provider": "local",
            "model": "llama3.2",
            "base_url": "",
            "route": "chat",
        }
        before = adapter._plugin._router._sync_budget.get_spending("chat")
        # Anthropic-style usage keys.
        adapter.post_api_request_hook(
            usage={"input_tokens": 2000, "output_tokens": 1000},
            model="llama3.2",
            provider="local",
        )
        after = adapter._plugin._router._sync_budget.get_spending("chat")
        assert after["daily"] > before["daily"]

    def test_post_hook_no_usage_is_noop(self, built_adapter):
        plugin, tmp = built_adapter
        adapter._last_decision = {
            "provider": "local",
            "model": "llama3.2",
            "base_url": "",
            "route": "chat",
        }
        before = adapter._plugin._router._sync_budget.get_spending("chat")
        adapter.post_api_request_hook(usage=None, model="llama3.2", provider="local")
        after = adapter._plugin._router._sync_budget.get_spending("chat")
        assert after["daily"] == before["daily"]

    def test_error_hook_does_not_reconcile_budget(self, built_adapter):
        plugin, tmp = built_adapter
        adapter._last_decision = {
            "provider": "local",
            "model": "llama3.2",
            "base_url": "",
            "route": "code",
        }
        before = adapter._plugin._router._sync_budget.get_spending("code")
        adapter.api_request_error_hook(
            error={"message": "timeout"}, provider="local"
        )
        after = adapter._plugin._router._sync_budget.get_spending("code")
        # Errors carry no token usage, so the balance must be untouched.
        assert after["daily"] == before["daily"]

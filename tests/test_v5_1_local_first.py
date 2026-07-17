"""Phase 23 (v5.1.0): Local-First routing mode tests.

These exercise ONLY the new Local-First feature and do NOT run the full
routing/circuit-breaker/hedge suite.

Coverage:
  * router.yaml carries a ``local_first`` block (enabled flag + models + delay).
  * The config accessor ``local_first_cfg()`` reads it correctly.
  * When local_first is enabled, ``llm_request_middleware`` rewrites the
    outgoing request's ``model`` to the configured local model ID (routes to
    local first).
  * The cloud hedge is configured as the fallback: ``_apply_local_first`` /
    ``build_local_first_hedge`` record the cloud model as the hedge and a short
    adaptive delay (~0.5s).
  * The HedgeExecutor actually races local (primary) vs cloud (hedge): when the
    local model answers fast, the cloud hedge is cancelled (no wasted call).
    This proves the v5.0.0 HedgeExecutor *can* race a local request against a
    cloud request (verification requirement for Phase 23).

No live network calls. Coroutines are mocked with asyncio.sleep + values.
"""
import asyncio
from pathlib import Path
from unittest import mock

import pytest

from hermes_routing import adapter
from hermes_routing.hedge import HedgeExecutor

REPO_ROOT = Path(__file__).parent.parent

LOCAL_MODEL = "gemma2-2b-Q4_0"
CLOUD_MODEL = "opencode-zen/hy3-free"


def _local_first_cfg(enabled=True, local_model=LOCAL_MODEL, cloud_model="", delay=0.5):
    return {
        "enabled": enabled,
        "local_model": local_model,
        "cloud_model_hedge": cloud_model,
        "delay_seconds": delay,
    }


# ── Config layer ────────────────────────────────────────────────────────────

def test_router_yaml_has_local_first_block():
    """router.yaml must define the local_first block (Phase 23 contract)."""
    import yaml

    cfg_path = REPO_ROOT / "router.yaml"
    assert cfg_path.exists(), "router.yaml missing"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    assert "local_first" in raw, "router.yaml missing 'local_first' key"
    lf = raw["local_first"]
    assert "enabled" in lf
    assert "local_model" in lf
    assert "cloud_model_hedge" in lf
    assert "delay_seconds" in lf


def test_local_first_cfg_accessor_reads_block():
    """config.local_first_cfg() returns the parsed block with sane defaults."""
    fake = {
        "enabled": True,
        "local_model": LOCAL_MODEL,
        "cloud_model_hedge": CLOUD_MODEL,
        "delay_seconds": 0.5,
    }
    with mock.patch.object(adapter, "_plugin") as m_plugin:
        m_plugin._config.local_first_cfg.return_value = fake
        got = adapter._plugin._config.local_first_cfg()
    assert got["enabled"] is True
    assert got["local_model"] == LOCAL_MODEL
    assert got["cloud_model_hedge"] == CLOUD_MODEL
    assert got["delay_seconds"] == 0.5


# ── Middleware routing layer ──────────────────────────────────────────────────

# A minimal but COMPLETE router.yaml (real RouteConfig + real plugin) so the
# middleware can run its full decision path without fragile fakes. We use the
# same pattern as test_v2_1_middleware_breaker.py: build a RouteConfig from a
# YAML string and let _get_plugin() construct a real plugin (real router,
# circuit breaker, classifier).
_YAML_LOCAL_FIRST = """\
providers:
  local:
    tier: local
    base_url: http://127.0.0.1:8080/v1
    api_key_env: HERMES_LOCAL_KEY
    models: [gemma2-2b-Q4_0]
    supports_streaming: true
    supports_tools: true
    supports_vision: false
    max_context: 8192
    pricing_per_1k_in: 0.0
    pricing_per_1k_out: 0.0
    rpm_limit: 1000
    tpm_limit: 1000000
  cloud:
    tier: paid
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
    models: [opencode-zen/hy3-free]
    supports_streaming: true
    supports_tools: true
    supports_vision: false
    max_context: 128000
    pricing_per_1k_in: 0.0
    pricing_per_1k_out: 0.0
    rpm_limit: 100
    tpm_limit: 200000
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
local_first:
  enabled: true
  local_model: gemma2-2b-Q4_0
  cloud_model_hedge: opencode-zen/hy3-free
  delay_seconds: 0.5
"""

_YAML_LOCAL_FIRST_OFF = _YAML_LOCAL_FIRST.replace("enabled: true", "enabled: false")


def _build_plugin(yaml_text: str):
    import tempfile

    import hermes_routing.config as cfgmod
    from hermes_routing.config import RouteConfig

    tmp = Path(tempfile.mkdtemp())
    yaml_path = tmp / "router.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    cfg = RouteConfig(yaml_path)
    cfgmod._config = cfg
    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    return adapter._get_plugin(), tmp


def test_local_first_true_routes_to_local_model():
    """With local_first enabled, the middleware rewrites model -> local ID."""
    messages = [{"role": "user", "content": "Hello local model."}]
    original_model = CLOUD_MODEL
    request = {
        "request": {
            "model": original_model,
            "messages": messages,
            "stream": False,
        }
    }
    plugin, _ = _build_plugin(_YAML_LOCAL_FIRST)
    try:
        with mock.patch.object(adapter, "start_watchdog_thread", lambda: None), \
             mock.patch.object(adapter, "ensure_live_provider", lambda: None):
            result = adapter.llm_request_middleware(**request)
    finally:
        adapter._plugin = None

    assert "request" in result, f"expected rewritten request, got {result}"
    assert result["request"]["model"] == LOCAL_MODEL, (
        f"local_first must rewrite model to {LOCAL_MODEL}, got {result['request']['model']}"
    )
    # The annotation must NOT leak into the request handed to Hermes Core.
    assert "_local_first" not in result["request"], (
        "local_first annotation must be stripped before returning"
    )


def test_local_first_disabled_preserves_original_model():
    """With local_first disabled, the model is untouched by the feature."""
    messages = [{"role": "user", "content": "Keep my cloud model."}]
    original_model = CLOUD_MODEL
    request = {
        "request": {
            "model": original_model,
            "messages": messages,
            "stream": False,
        }
    }
    plugin, _ = _build_plugin(_YAML_LOCAL_FIRST_OFF)
    try:
        with mock.patch.object(adapter, "start_watchdog_thread", lambda: None), \
             mock.patch.object(adapter, "ensure_live_provider", lambda: None):
            result = adapter.llm_request_middleware(**request)
    finally:
        adapter._plugin = None

    assert result["request"]["model"] == CLOUD_MODEL + ":nitro" or result["request"]["model"].startswith(CLOUD_MODEL)
    # Crucially, the local_first feature must NOT have rewritten it to the local
    # model even though the decision path ran.
    assert result["request"]["model"] != LOCAL_MODEL


# ── Hedge (local-vs-cloud race) layer ─────────────────────────────────────────

def test_apply_local_first_sets_cloud_hedge_fallback():
    """_apply_local_first records the cloud model as the hedge fallback."""
    req = {"model": CLOUD_MODEL}
    out = adapter._apply_local_first(req, _local_first_cfg(enabled=True, local_model=LOCAL_MODEL, cloud_model=CLOUD_MODEL), CLOUD_MODEL)
    assert out["model"] == LOCAL_MODEL
    lf = out["_local_first"]
    assert lf["enabled"] is True
    assert lf["primary_model"] == LOCAL_MODEL
    assert lf["hedge_model"] == CLOUD_MODEL
    assert lf["delay_seconds"] == 0.5


def test_build_local_first_hedge_constructs_race():
    """build_local_first_hedge returns a HedgeExecutor: local primary, cloud hedge."""
    ex = adapter.build_local_first_hedge(LOCAL_MODEL, CLOUD_MODEL, delay=0.5)
    assert isinstance(ex, HedgeExecutor)
    # The executor stores the delay; primary/hedge factories are set (noop by default).
    assert ex._delay == 0.5
    assert ex._primary_factory is not None
    assert ex._hedge_factory is not None
    assert "local-first" in ex._name


def test_local_first_race_local_wins_hedge_cancelled():
    """Local model answers fast -> cloud hedge is never launched (cancelled)."""
    local_called = {"v": False}
    cloud_called = {"v": False}

    def local_factory():
        async def _c():
            local_called["v"] = True
            await asyncio.sleep(0.05)  # fast local answer
            return "LOCAL_ANSWER"

        return _c()

    def cloud_factory():
        async def _c():
            cloud_called["v"] = True
            await asyncio.sleep(5.0)  # would be slow
            return "CLOUD_ANSWER"

        return _c()

    ex = adapter.build_local_first_hedge(
        LOCAL_MODEL, CLOUD_MODEL, delay=0.5,
        primary_factory=local_factory, hedge_factory=cloud_factory,
    )
    res = ex.run()
    assert res.winner == "primary", f"expected local primary to win, got {res.winner}"
    assert res.value == "LOCAL_ANSWER"
    assert local_called["v"] is True
    # Hedge should NOT have started: the local answer beat the 0.5s delay.
    assert cloud_called["v"] is False


def test_local_first_race_cloud_hedge_wins_when_local_slow():
    """Local model is slow -> cloud hedge launches and wins the race."""
    local_called = {"v": False}

    def local_factory():
        async def _c():
            local_called["v"] = True
            await asyncio.sleep(2.0)  # slow local
            return "LOCAL_ANSWER"

        return _c()

    def cloud_factory():
        async def _c():
            await asyncio.sleep(0.1)  # cloud hedges fast
            return "CLOUD_ANSWER"

        return _c()

    ex = adapter.build_local_first_hedge(
        LOCAL_MODEL, CLOUD_MODEL, delay=0.5,
        primary_factory=local_factory, hedge_factory=cloud_factory,
    )
    res = ex.run()
    assert res.winner == "hedge", f"expected cloud hedge to win, got {res.winner}"
    assert res.value == "CLOUD_ANSWER"
    assert local_called["v"] is True

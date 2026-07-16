"""Immunity / Production-Freeze regression tests for hermes_routing.

These tests guard the FAILURE BOUNDARIES and CRITICAL INVARIANTS that protect
the Hermes integration seam. They are READ-ONLY against source: they import the
real modules and assert runtime behaviour. No source file is modified by running
them.

Coverage map (see DOCS/DO_NOT_BREAK.md section B):
  - malformed JSON provider response
  - HTTP 500
  - HTTP 429
  - timeout
  - connection failure
  - middleware failure passthrough (fail-open)
  - streaming bypass
  - auto-model bypass
  - no secret leakage (base_url / api_key never injected)
  - no metadata leakage (_routed_by_plugin must not escape)
  - model_dump() always JSON-serializable
  - StreamChoice preserves message + delta
  - circuit-breaker async escape (no "event loop already running")
  - entry points present (host contract)
"""
import asyncio
import json
import sys
import tempfile
from pathlib import Path

import pytest

plugin_dir = Path(__file__).parent.parent  # repo root IS the package
sys.path.insert(0, str(plugin_dir))

import httpx  # noqa: E402

from hermes_routing import (  # noqa: E402
    ChatCompletionRequest,
    ChatCompletionResponse,
    Message,
    ProviderGateway,
    ProviderSpec,
    ProviderTimeoutError,
    ProviderUnavailableError,
    StreamChoice,
    SyncCircuitBreaker,
    Usage,
)
from hermes_routing import adapter  # noqa: E402
from hermes_routing import circuit_breaker as cb_mod  # noqa: E402
from hermes_routing.config import RouteConfig  # noqa: E402
from hermes_routing.contract import Route  # noqa: E402
from hermes_routing.models import TokenUsage  # noqa: E402
from hermes_routing.provider_gateway import (  # noqa: E402
    ProviderAPIError,
    ProviderGatewayError,
)

# A minimal valid router.yaml (provider present so decide() can succeed).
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
  enabled: true
  retention_days: 30
  batch_size: 100
  flush_interval_seconds: 5.0
budgets:
  default:
    daily_limit_usd: 10.0
    monthly_limit_usd: 100.0
    alert_threshold_pct: 0.8
hedging:
  enabled: false
  default_threshold_ms: 5000
  max_hedge_attempts: 1
"""


def _build_real_adapter():
    """Build a real adapter plugin against a temp config (mirrors test_adapter_steps)."""
    import hermes_routing.config as cfgmod

    tmp = Path(tempfile.mkdtemp())
    yaml_path = tmp / "router.yaml"
    yaml_path.write_text(_YAML, encoding="utf-8")

    cfg = RouteConfig(yaml_path)
    cfg.replace_raw("telemetry", "db_path", str(tmp / "telemetry.db"))
    cfgmod._config = cfg

    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    plugin = adapter._get_plugin()
    return plugin, tmp, cfgmod


def _teardown_adapter(cfgmod):
    adapter._plugin = None
    adapter._router = None
    adapter._last_decision = None
    cfgmod._config = None


# ── Fake httpx client + gateway to drive the REAL error translation path ─────


class _FakeResponse:
    """Minimal httpx.Response stand-in for the non-streaming code path."""

    def __init__(self, status_code: int, body: bytes, json_ok: bool = True):
        self.status_code = status_code
        self._body = body
        self._json_ok = json_ok

    async def aread(self) -> bytes:
        return self._body

    def json(self):
        if not self._json_ok:
            raise json.JSONDecodeError("Expecting value", self._body.decode(), 0)
        return json.loads(self._body)

    async def aiter_lines(self):
        return
        yield  # pragma: no cover - generator body for typing only


class _FakeClient:
    """httpx.AsyncClient stand-in.

    `payload` is either an exception to raise (timeout/connect) or a
    _FakeResponse to return (HTTP status). Real httpx returns the response for
    4xx/5xx rather than raising, so the status-code branch in chat_completion
    is what maps them to ProviderAPIError.
    """

    def __init__(self, payload):
        self._payload = payload

    @property
    def is_closed(self) -> bool:
        return False

    async def request(self, *args, **kwargs):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _TranslatingGateway(ProviderGateway):
    """Routes through the REAL ProviderGateway._request so error translation runs."""

    def __init__(self, client):
        super().__init__()
        self._client = client

    async def _get_client(self):
        return self._client


class _CapturingGateway(ProviderGateway):
    """Records the JSON payload handed to _request and returns a stub 200 body."""

    def __init__(self):
        super().__init__()
        self.last_json: dict | None = None

    async def _request(self, method, url, provider, api_key, json_data=None, stream=False):
        self.last_json = json_data
        body = json.dumps(
            {
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        ).encode()
        return _FakeResponse(200, body, json_ok=True)


def _spec() -> ProviderSpec:
    return ProviderSpec(
        name="local",
        tier="local",
        base_url="http://localhost:11434/v1",
        api_key_env="OLLAMA_API_KEY",
        models=("llama3.2",),
    )


def _req() -> ChatCompletionRequest:
    return ChatCompletionRequest(model="llama3.2", messages=[Message(role="user", content="hi")])


# ── Failure-boundary: provider error taxonomy ────────────────────────────────


@pytest.mark.asyncio
async def test_malformed_json():
    """Malformed (invalid) provider JSON must become a result.error, not a crash."""

    class G(ProviderGateway):
        async def _request(self, method, url, provider, api_key, json_data=None, stream=False):
            return _FakeResponse(200, b"{not valid json", json_ok=False)

    gw = G()
    result = await gw.chat_completion(_spec(), "llama3.2", _req())
    assert result.error is not None
    assert isinstance(result.error, ProviderGatewayError)
    assert result.response is None


@pytest.mark.asyncio
async def test_http_500():
    gw = _TranslatingGateway(_FakeClient(_FakeResponse(500, b'{"error":{"message":"boom"}}')))
    with pytest.raises(ProviderAPIError) as exc:
        await gw.chat_completion(_spec(), "llama3.2", _req())
    assert exc.value.status_code == 500
    assert exc.value.retryable is True


@pytest.mark.asyncio
async def test_http_429():
    gw = _TranslatingGateway(_FakeClient(_FakeResponse(429, b'{"error":{"message":"rate"}}')))
    with pytest.raises(ProviderAPIError) as exc:
        await gw.chat_completion(_spec(), "llama3.2", _req())
    assert exc.value.status_code == 429
    assert exc.value.retryable is True


@pytest.mark.asyncio
async def test_timeout():
    gw = _TranslatingGateway(_FakeClient(httpx.TimeoutException("timed out")))
    with pytest.raises(ProviderTimeoutError):
        await gw.chat_completion(_spec(), "llama3.2", _req())


@pytest.mark.asyncio
async def test_connection_failure():
    gw = _TranslatingGateway(_FakeClient(httpx.ConnectError("conn refused")))
    with pytest.raises(ProviderUnavailableError):
        await gw.chat_completion(_spec(), "llama3.2", _req())


# ── No secret leakage ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_gateway_payload_has_no_secrets():
    """The OpenAI request payload must never carry api_key or base_url."""
    gw = _CapturingGateway()
    await gw.chat_completion(_spec(), "llama3.2", _req())
    assert gw.last_json is not None
    assert "api_key" not in gw.last_json
    assert "base_url" not in gw.last_json
    assert gw.last_json.get("model") == "llama3.2"


@pytest.mark.asyncio
async def test_adapter_never_injects_secrets():
    """The middleware must never write base_url/api_key into the rewritten request."""
    plugin, tmp, cfgmod = _build_real_adapter()
    try:
        out = adapter.llm_request_middleware(
            request={"model": "llama3.2"},
            model="llama3.2",
            messages=[{"role": "user", "content": "Hello there"}],
            tools=None,
            stream=False,
        )
        assert out is not None
        req = out["request"]
        assert "base_url" not in req
        assert "api_key" not in req
        assert "_routed_by_plugin" not in req
    finally:
        _teardown_adapter(cfgmod)


def test_model_dump_no_secrets():
    """Serialized models must not carry secret-bearing keys."""
    req = ChatCompletionRequest(model="m", messages=[Message(role="user", content="x")], stream=False)
    dumped = json.dumps(req.model_dump())
    assert "api_key" not in dumped
    assert "base_url" not in dumped


# ── No metadata leakage ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_middleware_no_metadata_leak():
    """_routed_by_plugin must not appear in the returned request or any dump."""
    plugin, tmp, cfgmod = _build_real_adapter()
    try:
        out = adapter.llm_request_middleware(
            request={"model": "llama3.2"},
            model="llama3.2",
            messages=[{"role": "user", "content": "Hi"}],
            tools=None,
            stream=False,
        )
        assert out is not None
        req = out["request"]
        assert "_routed_by_plugin" not in req
        dump = json.dumps(req)
        assert "_routed_by_plugin" not in dump
    finally:
        _teardown_adapter(cfgmod)


# ── Streaming & auto-model bypass ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_streaming_bypass_unchanged():
    """Streaming requests must bypass routing and return the request unchanged.

    Mirrors production: the adapter is fully initialized (router + live
    provider registered) before the middleware runs, so the V2.1 streaming
    path reaches its bypass branch instead of the unregistered fail-safe.
    """
    plugin, tmp, cfgmod = _build_real_adapter()
    try:
        adapter._register_live_provider("llama3.2", "http://localhost:11434/v1", "")
        req = {"model": "llama3.2", "stream": True, "messages": [{"role": "user", "content": "x"}]}
        out = adapter.llm_request_middleware(
            request=req, model="llama3.2", messages=req["messages"], tools=None, stream=True
        )
        assert out == {"request": req}
        assert "_routed_by_plugin" not in out["request"]
    finally:
        adapter.stop_watchdog_thread()
        _teardown_adapter(cfgmod)


@pytest.mark.asyncio
async def test_auto_model_bypass_unchanged():
    """Auto-model requests (model contains 'auto') must bypass routing unchanged.

    Mirrors production: adapter initialized (router + live provider) so the
    auto-model branch resolves and returns the request unchanged.
    """
    plugin, tmp, cfgmod = _build_real_adapter()
    try:
        adapter._register_live_provider("opencode-zen/auto-free", "http://localhost:20128/v1", "")
        req = {"model": "opencode-zen/auto-free", "messages": [{"role": "user", "content": "x"}]}
        out = adapter.llm_request_middleware(
            request=req, model="opencode-zen/auto-free", messages=req["messages"], tools=None, stream=False
        )
        assert out == {"request": req}
        assert "_routed_by_plugin" not in out["request"]
    finally:
        adapter.stop_watchdog_thread()
        _teardown_adapter(cfgmod)


# ── Fail-open passthrough ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_middleware_fail_open_passthrough(monkeypatch):
    """If routing fails, the middleware must pass the request through unchanged (return None)."""
    monkeypatch.setattr(adapter, "_get_plugin", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))

    req = {"model": "llama3.2", "messages": [{"role": "user", "content": "x"}]}
    out = adapter.llm_request_middleware(
        request=req, model="llama3.2", messages=req["messages"], tools=None, stream=False
    )
    # Fail-open: None means "pass through unchanged".
    assert out is None


@pytest.mark.asyncio
async def test_feedback_hooks_never_raise(monkeypatch):
    """Feedback hooks must never raise, even if the router cannot be resolved."""
    monkeypatch.setattr(
        adapter, "_require_router", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no router"))
    )
    adapter.api_request_error_hook(error={"message": "x"}, provider="local")
    adapter.post_api_request_hook(usage={"prompt_tokens": 1, "completion_tokens": 1}, model="m", provider="local")


# ── Serialization invariants ────────────────────────────────────────────────


def test_model_dump_json_serializable():
    """Every model_dump() surface must produce a JSON-serializable dict."""
    req = ChatCompletionRequest(
        model="m",
        messages=[Message(role="user", content="hi")],
        temperature=0.5,
        tools=[{"type": "function"}],
    )
    resp = ChatCompletionResponse(
        id="1",
        object="chat.completion",
        created=1,
        model="m",
        choices=[StreamChoice(index=0, message={"role": "assistant", "content": "hi"}, finish_reason="stop")],
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )
    for obj in (req, resp, StreamChoice(index=0, delta={"content": "x"}), TokenUsage(1, 1, 2)):
        data = obj.model_dump()
        assert isinstance(data, dict)
        json.dumps(data)  # raises if not JSON-serializable


def test_streamchoice_preserves_message_and_delta():
    """StreamChoice.model_dump() must expose both 'message' and 'delta' keys."""
    sc = StreamChoice(index=0, message={"role": "assistant", "content": "hi"}, delta={"content": "x"})
    d = sc.model_dump()
    assert "message" in d
    assert "delta" in d
    assert d["delta"] == {"content": "x"}
    json.dumps(d)


# ── Circuit-breaker async escape ─────────────────────────────────────────────


def test_sync_cb_runs_inside_running_loop():
    """SyncCircuitBreaker must work inside a running loop (worker-thread path)."""
    from hermes_routing.circuit_breaker import CircuitBreaker, CircuitBreakerConfig

    tmp = Path(tempfile.mkdtemp())
    db = str(tmp / "cb.db")
    cb = CircuitBreaker(CircuitBreakerConfig(), db_path=db)
    scb = SyncCircuitBreaker(cb)

    async def _run():
        # This runs inside an event loop, so SyncCircuitBreaker._run must NOT
        # raise "event loop already running".
        scb.record_failure("p", "boom")
        health = scb.get_health("p")
        can, reason = scb.can_execute("p")
        return health, can, reason

    health, can, reason = asyncio.run(_run())
    assert health is not None
    # After a single failure (threshold 5) the provider is still CLOSED -> allowed.
    assert can is True
    assert reason == "closed"
    # Now blow past the threshold and confirm it opens (real CB logic intact).
    for _ in range(5):
        scb.record_failure("p2", "boom")
    can2, reason2 = scb.can_execute("p2")
    assert can2 is False
    assert "open" in reason2.lower()


# ── decide() is the sync oracle (not route()) ───────────────────────────────


@pytest.mark.asyncio
async def test_decide_is_sync_oracle():
    """Router.decide() returns a Decision without executing any HTTP call."""
    plugin, tmp, cfgmod = _build_real_adapter()
    try:
        router = plugin._router
        decision = router.decide(route=Route.CHAT, model="llama3.2", messages=[{"role": "user", "content": "hi"}])
        assert decision.provider == "local"
        assert decision.model == "llama3.2"
    finally:
        _teardown_adapter(cfgmod)


# ── Entry points (host contract) ────────────────────────────────────────────


def test_entry_points_present():
    """Both Hermes entry points must be declared and point at the right targets."""
    import tomllib

    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    with pyproject.open("rb") as f:
        data = tomllib.load(f)
    eps = data["project"]["entry-points"]
    assert eps["hermes.plugins"]["routing"] == "hermes_routing.plugin:HermesRoutingPlugin"
    assert eps["hermes_agent.plugins"]["hermes_routing"] == "hermes_routing.adapter"
    assert hasattr(adapter, "register")

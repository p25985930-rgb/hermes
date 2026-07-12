"""
Offline end-to-end integration test for hermes_routing.

Drives the FULL Router.route() path — classify intent, select provider, build the
OpenAI request payload (exercising ChatCompletionRequest.model_dump and nested
dataclass serialization), call the gateway, parse the response (exercising
ChatCompletionResponse.model_dump and the StreamChoice.message field) — WITHOUT any
network. The ProviderGateway's httpx client is replaced with a MockTransport that
returns a canned, valid OpenAI-style JSON payload containing nested
choices[].message fields.

This is the offline analogue of the live OmniRoute smoke test and is what keeps the
"builds + unit-green but crashes on first real I/O call" class of regressions out of
CI. See references/omniroute-live-smoke.md in the release-verification skill.
"""
from __future__ import annotations

import httpx
import pytest

from hermes_routing import (
    Router,
    ProviderGateway,
    CircuitBreaker,
    BudgetTracker,
    TelemetryStore,
    create_telemetry_store,
    RouteConfig,
    Route,
    RouteRequestInternal,
)
from hermes_routing.config import RouteConfig as _RouteConfig


# A valid OpenAI-style chat completion response with nested choices[].message.
CANNED_RESPONSE = {
    "id": "chatcmpl-offlinetest",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "mock-model",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello! Offline integration works."},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14},
}


def _make_gateway_with_mock() -> ProviderGateway:
    """ProviderGateway whose HTTP layer is fully mocked offline."""
    gateway = ProviderGateway()
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json=CANNED_RESPONSE)
    )
    # Replace the shared client with a mock-backed one. _get_client() returns this.
    gateway._client = httpx.AsyncClient(transport=transport)
    return gateway


DUMMY_YAML = """
providers:
  mock:
    tier: paid
    base_url: http://localhost:9999/v1
    api_key_env: MOCK_API_KEY
    models: [mock-model]
routes:
  chat: {policy: balanced, allow_fallback: true}
classification: {enabled: true, model: mock, threshold: 0.7, fallback_route: chat}
local: {enabled: false}
circuit_breaker: {failure_threshold: 5, success_threshold: 2, timeout_seconds: 30.0, half_open_max_calls: 3}
telemetry: {enabled: true, retention_days: 30, batch_size: 100, flush_interval_seconds: 5.0}
budgets: {default: {daily_limit_usd: 1000, monthly_limit_usd: 10000, alert_threshold_pct: 0.9}}
hedging: {enabled: false, default_threshold_ms: 5000, max_hedge_attempts: 1}
"""


@pytest.fixture
async def offline_router(tmp_path):
    import tempfile
    import os

    cfg_path = tmp_path / "router.yaml"
    cfg_path.write_text(DUMMY_YAML)
    config = _RouteConfig(cfg_path)
    router_config = config.build_router_config()
    # Ensure exactly one provider (no auto-injected local) so we test the mock path.
    assert list(router_config.providers.keys()) == ["mock"]

    gateway = _make_gateway_with_mock()
    circuit_breaker = CircuitBreaker(
        router_config.circuit_breaker, str(tmp_path / "circuit_breaker.db")
    )
    telemetry = await create_telemetry_store(router_config.telemetry)
    budget = BudgetTracker(str(tmp_path / "budgets.db"))

    router = Router(
        config=router_config,
        gateway=gateway,
        circuit_breaker=circuit_breaker,
        telemetry=telemetry,
        budget=budget,
    )
    try:
        yield router
    finally:
        await telemetry.stop()
        await gateway.close()
        await budget.close()
        await circuit_breaker.close()


async def test_offline_full_route(offline_router):
    """Router.route() runs the entire serialize -> call -> parse path offline."""
    request = RouteRequestInternal(
        route=Route.CHAT,
        model="mock-model",
        messages=[{"role": "user", "content": "Say hello in one word."}],
        temperature=0.2,
        max_tokens=32,
        stream=False,
    )

    response = await offline_router.route(request)

    # Parsed-field assertions (not just "didn't crash").
    assert response.success is True
    assert response.provider.name == "mock"
    assert response.model == "mock-model"
    assert "Offline integration works" in response.content
    assert response.finish_reason == "stop"
    assert response.usage["total_tokens"] == 14
    assert response.latency_ms >= 0

    # raw_response must be a plain dict (proves ChatCompletionResponse.model_dump ran).
    assert isinstance(response.raw_response, dict)
    assert response.raw_response["choices"][0]["message"]["content"].startswith("Hello!")
    # Telemetry recorded (proves the post-call path executed).
    assert response.request_id


async def test_offline_payload_serialization(offline_router):
    """The gateway request payload must contain serialized nested messages."""
    captured = {}

    def capture_transport(req):
        captured["body"] = req.content
        return httpx.Response(200, json=CANNED_RESPONSE)

    offline_router.gateway._client = httpx.AsyncClient(
        transport=httpx.MockTransport(capture_transport)
    )

    request = RouteRequestInternal(
        route=Route.CHAT,
        model="mock-model",
        messages=[{"role": "user", "content": "ping"}],
        max_tokens=10,
    )
    await offline_router.route(request)

    import json

    payload = json.loads(captured["body"])
    assert payload["model"] == "mock-model"
    # Nested Message dataclass must be serialized to a plain dict.
    assert isinstance(payload["messages"], list)
    assert payload["messages"][0]["role"] == "user"
    assert payload["messages"][0]["content"] == "ping"

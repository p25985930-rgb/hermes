"""Phase 22 (v5.0.0): Response Cache read-path tests.

These exercise ONLY the new Response Cache layer inside the ``llm_request``
middleware — they do NOT run the full routing/circuit-breaker suite.

Coverage:
  * Identical prompts short-circuit the middleware and return the cached
    response (zero-latency path), never reaching routing.
  * Different prompts bypass the cache and fall through to normal routing
    (a ``{"request": ...}`` is returned, proving the cache did not fire).

The middleware starts a watchdog thread and registers the live provider at
the top of every call; both are best-effort but require a live router on the
real path. We no-op them so the middleware can be exercised in isolation, and
we patch the cache key so a deterministic miss is guaranteed for the bypass
test without needing a real router decision.
"""
import logging
import sys
from pathlib import Path
from unittest import mock

import pytest

# Import from the INSTALLED wheel in the venv (source of truth after rebuild).
from hermes_routing import adapter
from hermes_routing.cache import get_cache, hash_request

# Use a throwaway on-disk cache so test runs never pollute production data and
# never collide with a real cached entry.
_CACHE_DB = str(Path(__file__).parent / "response_cache_test.db")


@pytest.fixture(autouse=True)
def _isolate_cache():
    """Point the cache at a temp db and clear it before/after each test."""
    with mock.patch.dict(
        "os.environ",
        {"HERMES_ROUTING_CACHE_DB": _CACHE_DB, "HERMES_ROUTING_CACHE_DISABLED": ""},
    ):
        cache = get_cache()
        # Reset the singleton so it re-reads the patched env db path.
        import hermes_routing.cache as cache_mod

        cache_mod._default_cache = None
        fresh = get_cache()
        # Wipe any prior test rows.
        conn = fresh._connect()
        if conn is not None:
            conn.execute("DELETE FROM response_cache")
            conn.commit()
        yield
        fresh.close()
        cache_mod._default_cache = None


@pytest.fixture(autouse=True)
def _noop_middleware_side_effects():
    """No-op the watchdog + live-provider registration so we can call the
    middleware without a live router context."""
    with mock.patch.object(
        adapter, "start_watchdog_thread", lambda: None
    ), mock.patch.object(adapter, "ensure_live_provider", lambda: None):
        yield


def _fake_router_decision():
    """A minimal stand-in for a Router.decide() result."""

    class _Decision:
        provider = "hermes"
        model = "opencode-zen/hy3-free"
        base_url = "http://localhost:20128/v1"
        reason = "test"
        auto_route = False

    return _Decision()


def test_identical_prompts_return_cached_response():
    """Two identical requests must short-circuit and return the cached blob."""
    messages = [{"role": "user", "content": "What is the capital of France?"}]
    request = {"request": {"model": "opencode-zen/hy3-free", "messages": messages}}

    cached = {"choices": [{"message": {"role": "assistant", "content": "Paris."}}]}
    key = hash_request(request["request"])
    assert get_cache().put(key, cached) is True

    with mock.patch.object(adapter, "_get_plugin") as m_gp:
        # If the cache did NOT short-circuit, the middleware would consult the
        # router. Assert that never happens on a cache hit.
        result = adapter.llm_request_middleware(**request)

    m_gp.assert_not_called()
    assert result == {"response": cached}


def test_cache_hit_logs_info():
    """A cache hit must emit the mandated INFO log line."""
    messages = [{"role": "user", "content": "Repeatable prompt for log test."}]
    request = {"request": {"model": "opencode-zen/hy3-free", "messages": messages}}
    key = hash_request(request["request"])
    get_cache().put(key, {"cached": True})

    with mock.patch.object(adapter, "_get_plugin") as m_gp:
        with mock.patch.object(adapter.log, "info") as m_info:
            result = adapter.llm_request_middleware(**request)

    m_gp.assert_not_called()
    assert result == {"response": {"cached": True}}
    assert any(
        "Cache hit" in str(call.args) for call in m_info.call_args_list
    ), "Expected INFO 'Cache hit, returning cached response'"


def test_different_prompts_bypass_cache():
    """A prompt with no cached entry must bypass the cache and route normally.

    We guarantee a miss by forcing the cache key to an unknown value, then
    provide a fake router so the middleware completes its normal routing path
    and returns a ``{"request": ...}`` (proving the cache short-circuit did NOT
    fire).
    """
    messages = [{"role": "user", "content": "Something never cached before."}]
    request = {"request": {"model": "opencode-zen/hy3-free", "messages": messages}}

    class _FakeRouter:
        def decide(self, *a, **k):
            return _fake_router_decision()

    class _FakePlugin:
        _router = _FakeRouter()

    with mock.patch.object(
        adapter, "hash_request", lambda req: "never-present-key"
    ), mock.patch.object(
        adapter, "_get_plugin", lambda *a, **k: _FakePlugin()
    ), mock.patch.object(
        adapter, "_require_router", lambda: _FakePlugin()._router
    ):
        result = adapter.llm_request_middleware(**request)

    # Cache bypassed -> normal routing outcome, NOT a cached-response short-circuit.
    assert "response" not in result, "cache must not fire on a miss"
    assert result.get("request") is not None

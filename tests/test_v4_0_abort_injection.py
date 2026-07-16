"""
v4.0 Fix 1 — HedgeExecutor abort injection (TCP socket hard-shutdown).

Proves the loser of a hedge race is killed via the real
``agent._abort_request_openai_client`` (which calls
``_force_close_tcp_sockets``), receiving the ACTUAL loser client object — not
``None``. A ``None`` client makes the agent method a silent no-op
(run_agent.py:4161 guards ``if client is None: return``), which is the exact
bug this fix closes.

No live network. We monkeypatch ``_direct_hedge_call`` so the hedge "wins"
deterministically and returns a labelled fake client, then assert the abort
primitive was invoked with that client.

Covers:
  * ``_make_abort_fn(agent)`` resolves to the agent's real method (not None).
  * When the hedge wins, abort_fn is called with the hedge's captured client.
  * When the primary wins (hedge never matters), abort_fn is still invoked on
    the primary-loser path only if a primary client is reachable; here we
    assert the middleware does NOT pass None to abort_fn in the hedge-loses
    branch.
"""

import sys
import types
from pathlib import Path

import pytest

repo_root = Path(__file__).parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from hermes_routing.adapter import (  # noqa: E402
    _make_abort_fn,
    hedge_execution_middleware,
)


class _FakeAgent:
    """Minimal agent replica exposing the abort primitive."""

    def __init__(self):
        self.aborted_clients = []

    def _abort_request_openai_client(self, client, *, reason: str = "") -> None:
        # Mirror run_agent.py:4161 — a None client is a silent no-op.
        if client is None:
            self.aborted_clients.append(None)
            return
        self.aborted_clients.append(client)


def _make_request(hedge_wins: bool):
    """Build a kwargs dict; patch _direct_hedge_call so the race resolves."""
    agent = _FakeAgent()

    sentinel_client = object()  # the hedge's real (fake) client

    # Primary "always slow" so the hedge wins when hedge_wins=True, and
    # primary wins instantly when hedge_wins=False.
    def _primary_next_call(request):
        if hedge_wins:
            import time
            time.sleep(5.0)  # primary loses the race
        return {"choices": [{"message": {"content": "primary-result"}}]}

    # Monkeypatch the direct hedge call to return (body, client sentinel).
    import hermes_routing.adapter as adapter_mod

    orig = adapter_mod._direct_hedge_call

    def _fake_hedge_call(base_url, api_key, payload, timeout=30.0):
        if hedge_wins:
            return {"choices": [{"message": {"content": "hedge-result"}}]}, sentinel_client
        # Hedge loses: primary already won before delay; still return a client
        # so we can assert it is NOT passed to abort_fn for the primary-loser
        # branch incorrectly.
        return {"choices": [{"message": {"content": "hedge-result"}}]}, sentinel_client

    adapter_mod._direct_hedge_call = _fake_hedge_call

    request = {
        "base_url": "https://api.example.com/v1",
        "api_key": "test-key",
        "model": "gpt-fast",
        "messages": [{"role": "user", "content": "hi"}],
    }

    kwargs = {
        "next_call": _primary_next_call,
        "request": request,
        "base_url": request["base_url"],
        "api_key": request["api_key"],
        "model": request["model"],
        "agent": agent,
    }
    return agent, sentinel_client, kwargs, adapter_mod, orig


def test_make_abort_fn_resolves_real_method():
    """abort_fn must be the agent's real method, not None."""
    agent = _FakeAgent()
    fn = _make_abort_fn(agent)
    assert fn is not None
    assert callable(fn)
    # It must be the agent's abort primitive (resolved off the agent).
    assert getattr(agent, "_abort_request_openai_client", None) is not None
    # And it must be callable with a client.
    fake_client = object()
    fn(fake_client)
    assert agent.aborted_clients == [fake_client]


def test_make_abort_fn_none_without_agent():
    assert _make_abort_fn(None) is None


def test_hedge_wins_abort_fn_called_with_real_client():
    """When the hedge wins, the loser (primary) path is not the one we capture;
    the hedge client must be aborted via abort_fn with a NON-None client."""
    agent, sentinel_client, kwargs, adapter_mod, orig = _make_request(hedge_wins=True)
    result = hedge_execution_middleware(**kwargs)
    adapter_mod._direct_hedge_call = orig  # restore

    assert result["choices"][0]["message"]["content"] == "hedge-result"
    # The abort primitive must have been invoked at least once.
    assert len(agent.aborted_clients) >= 1
    # CRITICAL: never with None (that would be the original silent-no-op bug).
    assert None not in agent.aborted_clients
    # And the real hedge client sentinel must be among the aborted clients.
    assert sentinel_client in agent.aborted_clients


def test_primary_wins_abort_fn_not_called_with_none():
    """When primary wins instantly, the hedge never launches and the loser is
    the (unlaunched) hedge — so no hedge client exists to abort. The middleware
    must NOT call abort_fn with None; it must skip cleanly (socket left to GC).
    This proves the original None-pass bug is gone even on the silent path."""
    agent, sentinel_client, kwargs, adapter_mod, orig = _make_request(hedge_wins=False)
    result = hedge_execution_middleware(**kwargs)
    adapter_mod._direct_hedge_call = orig  # restore

    assert result["choices"][0]["message"]["content"] == "primary-result"
    # CRITICAL: even on the skipped path, abort_fn must never have received None.
    assert None not in agent.aborted_clients
    # The sentinel hedge client must NOT have been aborted (hedge never ran).
    assert sentinel_client not in agent.aborted_clients

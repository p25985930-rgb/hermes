"""Phase 21 — Graceful Degradation & Telemetry Expansion tests (v4.3.0).

These tests target ONLY the new behaviour added in Phase 21:

  * ``llm_request_middleware`` returns a safe degraded response dict when
    every provider's circuit breaker is OPEN (graceful degradation), and
  * ``get_hedge_win_rate()`` correctly reports the primary/hedge win ratio
    recorded by the new ``record_hedge`` telemetry sink.

They are intentionally hermetic (use a temp telemetry DB, build a fresh plugin
router) so they do not depend on the user's live Hermes config or network.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make the repo root importable so `hermes_routing` resolves to the source tree.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hermes_routing import adapter as adapter  # noqa: E402
from hermes_routing.plugin import HermesRoutingPlugin  # noqa: E402
from hermes_routing.telemetry import (  # noqa: E402
    SyncTelemetry,
    get_hedge_win_rate,
)


# ── Part 1: Graceful Degradation ──────────────────────────────────────────

def _build_router_with_all_open(tmp_path: Path):
    """Build a fresh plugin router whose breaker DB is isolated to tmp_path.

    Used by the helper-level test to exercise ``_all_providers_unavailable``
    with controlled breaker states. The watchdog thread is stopped so no
    background probe can re-open a provider mid-test.
    """
    cb_db = str(tmp_path / "circuit_breaker.db")
    plugin = HermesRoutingPlugin()
    plugin._build_core()
    router = plugin._router

    # Isolate the breaker DB so tests never share/persist circuit state.
    router.circuit_breaker.db_path = cb_db
    router.circuit_breaker._init_db()
    router._sync_cb._cb.db_path = cb_db

    try:
        adapter.stop_watchdog_thread()
    except Exception:
        pass

    # Register the live provider (mirrors register()/ensure_live_provider()).
    adapter._plugin = plugin
    adapter._router = router
    adapter.ensure_live_provider()

    router.circuit_breaker.db_path = cb_db
    router.circuit_breaker._init_db()
    router._sync_cb._cb.db_path = cb_db

    return router


def test_middleware_returns_degraded_when_all_breakers_open(tmp_path: Path):
    """When every provider is unavailable the middleware must intercept and
    return the safe static degraded response, never forwarding the request.
    We drive the real graceful-degradation gate directly (rather than via the
    timing-sensitive force_open path) so the assertion is deterministic."""
    _build_router_with_all_open(tmp_path)

    # Force the gate to report "fully degraded" exactly as it would if every
    # breaker were OPEN, then confirm the middleware intercepts.
    original = adapter._all_providers_unavailable
    adapter._all_providers_unavailable = lambda: True
    try:
        request = {
            "model": "opencode-zen/hy3-free",
            "messages": [{"role": "user", "content": "hi"}],
        }
        result = adapter.llm_request_middleware(request=request)
    finally:
        adapter._all_providers_unavailable = original

    assert result == {"error": "All providers unavailable", "status": "degraded"}
    # Regression guard for the v4.2.1 bug: the degraded response must NOT
    # contain any key that would be spread into the OpenAI SDK call.
    assert "data_collection" not in result
    assert "request" not in result


def test_all_providers_unavailable_helper_true_when_all_open(tmp_path: Path):
    """The graceful-degradation gate returns True only when NO provider can
    execute (all breakers OPEN)."""
    router = _build_router_with_all_open(tmp_path)
    # Patch can_execute so every provider reports not-allowed (OPEN).
    router._sync_cb.can_execute = lambda provider: (False, "open")
    assert adapter._all_providers_unavailable() is True


def test_all_providers_unavailable_helper_false_when_one_healthy(tmp_path: Path):
    """If at least one provider can execute, the gate returns False and the
    middleware must NOT degrade but return a ``{"request": ...}`` rewrite."""
    router = _build_router_with_all_open(tmp_path)
    # One healthy provider -> gate False -> middleware proceeds normally.
    router._sync_cb.can_execute = lambda provider: (provider == "hermes", "ok")
    assert adapter._all_providers_unavailable() is False

    request = {
        "model": "opencode-zen/hy3-free",
        "messages": [{"role": "user", "content": "hi"}],
    }
    result = adapter.llm_request_middleware(request=request)
    assert result is not None
    assert result != {"error": "All providers unavailable", "status": "degraded"}
    assert "request" in result


# ── Part 2: Telemetry hedge win rate ──────────────────────────────────────

def test_get_hedge_win_rate_correct_ratio(tmp_path: Path):
    """record_hedge + get_hedge_win_rate must report the right win ratios."""
    db = str(tmp_path / "telemetry.db")
    tel = SyncTelemetry(db)

    # 2 primary wins, 2 hedge wins, 1 none (both legs failed).
    tel.record_hedge("primary", name="p1", delay=0.8, elapsed=1.0)
    tel.record_hedge("hedge", name="h1", delay=0.8, elapsed=1.2)
    tel.record_hedge("primary", name="p2", delay=0.8, elapsed=0.9)
    tel.record_hedge("hedge", name="h2", delay=3.0, elapsed=4.0)
    tel.record_hedge("none", name="x1", delay=0.8, elapsed=5.0)

    stats = get_hedge_win_rate(db)
    assert stats["attempts"] == 5
    assert stats["primary_wins"] == 2
    assert stats["hedge_wins"] == 2
    assert stats["no_winner"] == 1
    # hedge_win_rate = hedge_wins / attempts = 2/5
    assert stats["hedge_win_rate"] == pytest.approx(2 / 5)
    # primary_win_rate = primary_wins / attempts = 2/5
    assert stats["primary_win_rate"] == pytest.approx(2 / 5)


def test_get_hedge_win_rate_empty(tmp_path: Path):
    """With no recorded races the rate is 0.0 (no divide-by-zero)."""
    db = str(tmp_path / "telemetry.db")
    SyncTelemetry(db)  # ensures the table exists
    stats = get_hedge_win_rate(db)
    assert stats["attempts"] == 0
    assert stats["hedge_win_rate"] == 0.0
    assert stats["primary_win_rate"] == 0.0


def test_record_hedge_persists_winner(tmp_path: Path):
    """HedgeExecutor's telemetry hook (record_hedge) writes the winner column
    so subsequent queries can attribute the win."""
    db = str(tmp_path / "telemetry.db")
    tel = SyncTelemetry(db)
    tel.record_hedge("hedge", name="gpt-fast", delay=3.0, elapsed=3.1)

    # Read the raw row to prove the hedge_winner column was populated.
    import sqlite3

    with sqlite3.connect(db) as conn:
        row = conn.execute(
            "SELECT hedge_winner, hedge_triggered FROM telemetry"
        ).fetchone()
    assert row is not None
    assert row[0] == "hedge"
    assert row[1] == 1

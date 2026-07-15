"""
Phase 7 (v2.3) self-healing watchdog tests for hermes_routing.

Covers:
  * Watchdog.run_once forces the CircuitBreaker OPEN after N consecutive probe
    failures (proactive failover trigger) — endpoint mocked to fail.
  * Watchdog.run_once resets the CircuitBreaker to CLOSED after N consecutive
    probe successes (self-healing recovery) — endpoint mocked to recover.
  * The forced-open state is visible through the adapter's SyncCircuitBreaker
    (the exact object llm_request_middleware consults), proving end-to-end
    integration with the existing breaker path.
  * register() schedules the watchdog task on a running loop (wiring check).
  * start_watchdog returns None (never raises) when no loop is running.

Runs WITHOUT the full suite and WITHOUT any live network calls (probe injected).
Targeted per the Phase 7 execution rules.
"""
import asyncio
import sys
import tempfile
from pathlib import Path

import pytest

repo_root = Path(__file__).parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from hermes_routing import adapter  # noqa: E402
from hermes_routing.circuit_breaker import (  # noqa: E402
    CircuitBreaker,
    SyncCircuitBreaker,
)
from hermes_routing.models import CircuitBreakerConfig  # noqa: E402
from hermes_routing.watchdog import (  # noqa: E402
    Watchdog,
    start_watchdog,
    DEFAULT_ENDPOINT,
)


def _make_breaker() -> CircuitBreaker:
    tmp = Path(tempfile.mkdtemp()) / "cb.db"
    return CircuitBreaker(CircuitBreakerConfig(), db_path=str(tmp))


@pytest.fixture
def breaker() -> CircuitBreaker:
    return _make_breaker()


@pytest.fixture
def built_adapter():
    """Self-contained mirror of test_v2_1's fixture: build the plugin core so
    _require_router() works, reset module caches. Uses a temp router.yaml."""
    tmp = Path(tempfile.mkdtemp())
    yaml_path = tmp / "router.yaml"
    yaml_path.write_text(
        "providers:\n"
        "  local:\n"
        "    tier: local\n"
        "    base_url: http://localhost:11434/v1\n"
        "    api_key_env: OLLAMA_API_KEY\n"
        "    models: [llama3.2]\n"
        "    supports_streaming: true\n"
        "    supports_tools: true\n"
        "    supports_vision: false\n"
        "    max_context: 8192\n"
        "    pricing_per_1k_in: 0.001\n"
        "    pricing_per_1k_out: 0.002\n"
        "    rpm_limit: 1000\n"
        "    tpm_limit: 1000000\n"
        "routes:\n"
        "  chat:\n"
        "    policy: balanced\n"
        "classification:\n"
        "  enabled: true\n"
        "  model: local\n"
        "  threshold: 0.7\n"
        "  fallback_route: chat\n"
        "circuit_breaker:\n"
        "  failure_threshold: 5\n"
        "  success_threshold: 2\n"
        "  timeout_seconds: 30.0\n"
        "  half_open_max_calls: 3\n"
        "telemetry:\n"
        "  enabled: false\n"
        "budgets:\n"
        "  default:\n"
        "    daily_limit_usd: 10.0\n"
        "    monthly_limit_usd: 100.0\n"
        "    alert_threshold_pct: 0.8\n",
        encoding="utf-8",
    )
    import hermes_routing.config as cfgmod
    from hermes_routing.config import RouteConfig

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


def _failing_probe():
    async def _p() -> bool:
        return False
    return _p


def _ok_probe():
    async def _p() -> bool:
        return True
    return _p


def test_run_once_trips_open_after_threshold(breaker):
    async def _go():
        wd = Watchdog(
            breaker, provider_key="hermes", consecutive_threshold=3,
            probe=_failing_probe(),
        )
        await wd.run_once()
        await wd.run_once()
        health = await breaker.async_get_health("hermes")
        assert health.state.value == "closed"  # 2 failures < threshold
        await wd.run_once()
        health = await breaker.async_get_health("hermes")
        assert health.state.value == "open"   # 3rd failure trips it
        assert wd.consecutive_failures == 3
    asyncio.run(_go())


def test_run_once_resets_closed_after_threshold(breaker):
    async def _go():
        # Start OPEN (simulating a prior watchdog trip / live failures).
        await breaker.async_force_open("hermes", reason="setup")
        assert (await breaker.async_get_health("hermes")).state.value == "open"

        wd = Watchdog(
            breaker, provider_key="hermes", consecutive_threshold=3,
            probe=_ok_probe(),
        )
        await wd.run_once()
        await wd.run_once()
        assert (await breaker.async_get_health("hermes")).state.value == "open"
        await wd.run_once()  # 3rd success -> reset
        assert (await breaker.async_get_health("hermes")).state.value == "closed"
        assert wd.consecutive_successes == 3
    asyncio.run(_go())


def test_force_open_visible_via_adapter_sync_cb(breaker):
    """The adapter consults _sync_cb wrapping this same breaker instance."""
    async def _go():
        sync = SyncCircuitBreaker(breaker)
        await breaker.async_force_open("hermes", reason="watchdog")
        allowed, _reason = sync.can_execute("hermes")
        assert allowed is False
        await breaker.async_reset("hermes")
        allowed, _reason = sync.can_execute("hermes")
        assert allowed is True
    asyncio.run(_go())


def test_start_watchdog_schedules_on_running_loop(breaker):
    async def _go():
        state = {"n": 0}

        async def _flaky() -> bool:
            state["n"] += 1
            return False

        task = start_watchdog(
            breaker, provider_key="hermes", interval_seconds=0.01,
            consecutive_threshold=3, probe=_flaky,
        )
        assert task is not None
        await asyncio.sleep(0.12)  # let several cycles run
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        assert (await breaker.async_get_health("hermes")).state.value == "open"
    asyncio.run(_go())


def test_start_watchdog_no_loop_returns_none(breaker):
    # Outside a running loop, start_watchdog must return None (not raise).
    assert start_watchdog(breaker) is None


def test_register_starts_watchdog_on_running_loop(built_adapter):
    """register() must schedule the watchdog on the running loop."""
    plugin, _ = built_adapter
    import hermes_routing.watchdog as wdmod

    orig = wdmod.start_watchdog

    def _patched(cb, **kw):
        return start_watchdog(
            cb, interval_seconds=0.01, probe=_ok_probe(), **kw
        )

    class _Ctx:
        def register_middleware(self, *a, **k):
            pass

        def register_hook(self, *a, **k):
            pass

    wdmod.start_watchdog = _patched
    try:
        async def _go():
            adapter.register(_Ctx())
            assert adapter._watchdog_task is not None
            adapter._watchdog_task.cancel()
            adapter._watchdog_task = None

        asyncio.run(_go())
    finally:
        wdmod.start_watchdog = orig
        adapter._watchdog_task = None

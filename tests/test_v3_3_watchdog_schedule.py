"""
Phase 11 (v3.3) watchdog-scheduling + concrete-model-brains tests.

Two positive fixes ship in v3.3.0:

  (A) Watchdog scheduling on the LIVE loop.
      Historically ``register()`` ran in a synchronous, loop-less context, so
      ``start_watchdog()`` returned ``None`` and the watchdog never ran its 60s
      ping loop. The fix schedules it on the FIRST ``llm_request_middleware``
      call, which executes inside Hermes's live runtime asyncio loop. This test
      proves the watchdog task is actually created (and trips the breaker) when
      the middleware runs inside a running loop, while register() (loop-less on
      the real host) does NOT schedule it.

  (B) router.yaml brains use CONCRETE model IDs as primary (no ``auto/*`` primary).
      ``auto/*`` primaries set ``auto_route=True`` -> the adapter SKIPS the model
      rewrite, so capability routing never switches the model. This test asserts
      every ``brains.*.primary`` is a concrete ``provider/model`` token, and that
      a routed request whose brain primary differs from the default actually
      rewrites the model string.

Runs WITHOUT the full suite and WITHOUT any live network calls (probe injected).
Targeted per the Phase 11 execution rules.
"""
import asyncio
import sys
import tempfile
import threading
from pathlib import Path

import pytest

repo_root = Path(__file__).parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import yaml  # noqa: E402

from hermes_routing import adapter  # noqa: E402
from hermes_routing.adapter import _live_provider_key  # noqa: E402
from hermes_routing.circuit_breaker import CircuitBreaker, SyncCircuitBreaker  # noqa: E402
from hermes_routing.models import CircuitBreakerConfig  # noqa: E402
from hermes_routing.watchdog import Watchdog, start_watchdog, DEFAULT_ENDPOINT  # noqa: E402

REPO_ROOT = Path(__file__).parent.parent


@pytest.fixture
def breaker() -> CircuitBreaker:
    tmp = Path(tempfile.mkdtemp()) / "cb.db"
    return CircuitBreaker(CircuitBreakerConfig(), db_path=str(tmp))


@pytest.fixture
def built_adapter():
    """Self-contained mirror of test_v2_3's fixture: build the plugin core so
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


def _ok_probe():
    async def _p() -> bool:
        return True
    return _p


def _failing_probe():
    async def _p() -> bool:
        return False
    return _p


class _Ctx:
    def register_middleware(self, *a, **k):
        pass

    def register_hook(self, *a, **k):
        pass


def _run_register_loop_less():
    """Simulate Hermes's loader: register() is invoked from a thread with NO
    running asyncio loop (the real host condition)."""
    adapter.register(_Ctx())


# ── (A) Watchdog now schedules on the live (middleware) loop ────────────────

def test_register_loop_less_does_not_schedule_watchdog(built_adapter):
    """On the real host register() runs loop-less; it must NOT bind the
    watchdog (start_watchdog returns None without a running loop)."""
    plugin, _ = built_adapter

    def _go():
        _run_register_loop_less()

    t = threading.Thread(target=_go)
    t.start()
    t.join(timeout=10)
    assert adapter._watchdog_task is None, (
        "register() must not schedule the watchdog (no running loop on host loader)"
    )


def test_middleware_schedules_watchdog_on_live_loop(built_adapter):
    """The first llm_request_middleware call runs inside Hermes's live runtime
    loop, so the watchdog task MUST be created there."""
    plugin, _ = built_adapter
    import hermes_routing.watchdog as wdmod

    orig = wdmod.start_watchdog

    def _patched(cb, **kw):
        return start_watchdog(
            cb,
            interval_seconds=0.01,
            consecutive_threshold=3,
            probe=_failing_probe(),
            **kw,
        )

    wdmod.start_watchdog = _patched
    try:
        async def _go():
            # register() in a loop-less thread first (no scheduling).
            ev = threading.Event()

            def _r():
                _run_register_loop_less()
                ev.set()

            threading.Thread(target=_r).start()
            ev.wait(timeout=10)
            assert adapter._watchdog_task is None

            # Now the first middleware call on the live loop.
            adapter.llm_request_middleware(
                request={"model": "opencode-zen/hy3-free", "messages": [{"role": "user", "content": "hi"}]},
                model="opencode-zen/hy3-free",
                messages=[{"role": "user", "content": "hi"}],
                stream=False,
                user_pinned_model=False,
                api_request_id="t-v3_3",
            )
            assert adapter._watchdog_task is not None, (
                "middleware runs on the live loop — watchdog MUST be scheduled here"
            )
            await asyncio.sleep(0.12)
            task = adapter._watchdog_task
            assert task is not None
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        asyncio.run(_go())
    finally:
        wdmod.start_watchdog = orig
        adapter._watchdog_task = None


def test_middleware_watchdog_trips_breaker_on_live_loop(built_adapter):
    """End-to-end: the watchdog, scheduled on a live event loop, drives the SAME
    breaker the adapter's SyncCircuitBreaker consults, so a sustained (simulated)
    cloud outage flips it OPEN."""
    plugin, _ = built_adapter
    sync = SyncCircuitBreaker(adapter._require_router().circuit_breaker)

    async def _go():
        # Schedule on the live loop with an injected FAILING probe (no network).
        task = start_watchdog(
            adapter._require_router().circuit_breaker,
            provider_key=_live_provider_key,
            interval_seconds=0.01,
            consecutive_threshold=3,
            probe=_failing_probe(),
        )
        adapter._watchdog_task = task
        assert task is not None
        await asyncio.sleep(0.12)  # >3 failing probes at 0.01s interval
        assert (await adapter._require_router().circuit_breaker.async_get_health("hermes")).state.value == "open"
        # And the adapter's sync facade (used by the middleware gate) sees it:
        allowed, _ = sync.can_execute("hermes")
        assert allowed is False
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(_go())

def test_schedule_watchdog_idempotent(built_adapter):
    """schedule_watchdog_on_loop() must not create a second task while one runs."""
    plugin, _ = built_adapter

    async def _go():
        adapter.schedule_watchdog_on_loop()
        first = adapter._watchdog_task
        assert first is not None
        adapter.schedule_watchdog_on_loop()  # second call, same loop
        assert adapter._watchdog_task is first  # unchanged
        first.cancel()
        try:
            await first
        except asyncio.CancelledError:
            pass

    asyncio.run(_go())


# ── (B) router.yaml brains: no auto/* PRIMARY ──────────────────────────────

def test_brains_use_concrete_primary_models():
    """Every brains.*.primary must be a concrete provider/model token, never an
    auto/* alias (which would disable the model rewrite)."""
    cfg_path = REPO_ROOT / "router.yaml"
    assert cfg_path.exists(), "router.yaml missing"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    brains = data.get("brains", {})
    assert brains, "router.yaml has no brains: section"

    def _is_concrete(token: str) -> bool:
        return bool(token) and not token.startswith("auto/") and "/" in token

    violations = []
    for name, spec in brains.items():
        primary = spec.get("primary")
        if not _is_concrete(primary):
            violations.append(f"{name}.primary = {primary!r} (must be concrete provider/model)")
    assert not violations, "auto/* primaries still present:\n  " + "\n  ".join(violations)


def test_model_switching_rewrites_for_concrete_brains(built_adapter):
    """Integration: a prompt that classifies to a brain whose primary differs
    from the default model must rewrite the request model to that concrete ID."""
    plugin, _ = built_adapter
    # Load the REAL router.yaml (concrete primaries) into the plugin config.
    real_yaml = REPO_ROOT / "router.yaml"
    import hermes_routing.config as cfgmod
    from hermes_routing.config import RouteConfig
    cfgmod._config = RouteConfig(real_yaml)
    adapter._plugin = None
    adapter._router = None
    adapter._watchdog_task = None
    adapter._get_plugin()
    # Mirror what Hermes's register() does: register the live (wildcard "*")
    # OmniRoute provider so the capability router's decide() can accept concrete
    # opencode-zen/* tokens via pass-through. Without this, no provider matches.
    adapter._register_live_provider("opencode-zen/hy3-free", "http://localhost:20128/v1", "")

    # "fast" brain primary is opencode-zen/gpt-5.4-nano (differs from default
    # opencode-zen/hy3-free). A brief/quick request should route to it.
    fast_prompt = [{"role": "user", "content": "Quick, just tell me the capital of France."}]

    async def _go():
        out = adapter.llm_request_middleware(
            request={"model": "opencode-zen/hy3-free", "messages": fast_prompt, "stream": False},
            model="opencode-zen/hy3-free",
            messages=fast_prompt,
            stream=False,
            user_pinned_model=False,
            api_request_id="t-v3_3-switch",
        )
        rewritten = out["request"]["model"] if out else None
        assert rewritten is not None and rewritten != "opencode-zen/hy3-free", (
            f"concrete brain should rewrite the model; got {rewritten!r}"
        )

    asyncio.run(_go())

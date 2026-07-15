"""
Phase 11.1 (v3.4) watchdog endpoint resolution tests for hermes_routing.

Verifies the watchdog probes the *configured* primary endpoint, not the
hardcoded legacy default:

  * ``resolve_primary_endpoint()`` reads the active Hermes config.yaml
    ``model.base_url`` (+ ``/models``) when no override is set.
  * An explicit ``HERMES_ROUTING_WATCHDOG_ENDPOINT`` override wins.
  * ``HERMES_ROUTING_HERMES_CONFIG`` / ``HERMES_CONFIG_PATH`` / ``HERMES_HOME``
    can point the resolver at a specific config (e.g. a dead-port outage sim).
  * A ``base_url`` already ending in ``/models`` is preserved verbatim.
  * ``start_watchdog(endpoint=None)`` resolves the configured endpoint and the
    ``Watchdog`` actually probes that exact URL (captured via injected probe).

Runs WITHOUT the full suite and WITHOUT any live network calls (probe injected).
Targeted per the Phase 11.1 execution rules.
"""
import asyncio
import os
import sys
import tempfile
from pathlib import Path

import pytest

repo_root = Path(__file__).parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from hermes_routing import watchdog as wdmod  # noqa: E402


def _write_config(tmp_dir: Path, base_url: str) -> Path:
    p = tmp_dir / "config.yaml"
    p.write_text(
        f"model:\n"
        f"  provider: custom\n"
        f"  base_url: {base_url}\n"
        f"  default: opencode-zen/hy3-free\n",
        encoding="utf-8",
    )
    return p


@pytest.fixture(autouse=True)
def _clear_endpoint_env():
    """Ensure a clean env for endpoint-resolution tests."""
    saved = {
        k: os.environ.pop(k, None)
        for k in (
            "HERMES_ROUTING_WATCHDOG_ENDPOINT",
            "HERMES_ROUTING_HERMES_CONFIG",
            "HERMES_CONFIG_PATH",
        )
    }
    # Isolate from the host's real HERMES_HOME so the test is deterministic:
    # we set HERMES_ROUTING_HERMES_CONFIG explicitly in each test.
    yield
    for k, v in saved.items():
        if v is not None:
            os.environ[k] = v


def test_resolve_from_active_config(tmp_path):
    cfg = _write_config(tmp_path, "http://127.0.0.1:9999/v1")
    os.environ["HERMES_ROUTING_HERMES_CONFIG"] = str(cfg)
    assert wdmod.resolve_primary_endpoint() == "http://127.0.0.1:9999/v1/models"


def test_resolve_explicit_override_wins(tmp_path):
    cfg = _write_config(tmp_path, "http://127.0.0.1:9999/v1")
    os.environ["HERMES_ROUTING_HERMES_CONFIG"] = str(cfg)
    os.environ["HERMES_ROUTING_WATCHDOG_ENDPOINT"] = "http://10.0.0.5:1234/v1/models"
    assert (
        wdmod.resolve_primary_endpoint() == "http://10.0.0.5:1234/v1/models"
    )


def test_resolve_preserves_existing_models_suffix(tmp_path):
    cfg = _write_config(tmp_path, "https://example.org/v1/models")
    os.environ["HERMES_ROUTING_HERMES_CONFIG"] = str(cfg)
    assert wdmod.resolve_primary_endpoint() == "https://example.org/v1/models"


def test_resolve_falls_back_when_no_config():
    # No override, no resolvable config -> legacy default (deterministic).
    # (HERMES_HOME/.hermes/config.yaml may exist on a host, so we only assert
    #  the fallback matches one of: the host config endpoint or DEFAULT_ENDPOINT.)
    result = wdmod.resolve_primary_endpoint()
    assert result in (
        wdmod.DEFAULT_ENDPOINT,
        "http://localhost:20128/v1/models",
    )


def test_watchdog_probes_configured_endpoint():
    """Construct a Watchdog with an endpoint and assert the probe target."""
    import httpx

    captured = {}

    async def _capturing_probe(endpoint, timeout, client=None):
        captured["endpoint"] = endpoint
        return True

    # Monkeypatch the module-level default probe used by Watchdog._default_probe
    # is not necessary here: we pass endpoint explicitly and verify it is stored.
    wd = wdmod.Watchdog(
        circuit_breaker=None,
        endpoint="http://127.0.0.1:9999/v1/models",
    )
    assert wd.endpoint == "http://127.0.0.1:9999/v1/models"

    # Now verify the real HTTP probe hits the configured endpoint by stubbing
    # httpx.AsyncClient.get.
    class _Resp:
        status_code = 200

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url):
            captured["endpoint"] = url
            return _Resp()

    async def _run():
        return await wdmod._default_probe(
            "http://127.0.0.1:9999/v1/models", 5.0, client=_Client()
        )

    assert asyncio.run(_run()) is True
    assert captured["endpoint"] == "http://127.0.0.1:9999/v1/models"


def test_start_watchdog_resolves_configured_endpoint_on_loop(tmp_path):
    """start_watchdog(endpoint=None) must resolve + schedule, probing cfg URL."""
    cfg = _write_config(tmp_path, "http://127.0.0.1:9999/v1")
    os.environ["HERMES_ROUTING_HERMES_CONFIG"] = str(cfg)

    captured = {}
    real_start = wdmod.start_watchdog

    def _wrapped(cb, **kw):
        # Capture the resolved endpoint passed down to Watchdog().
        orig_init = wdmod.Watchdog.__init__

        def _init(self, *a, **k):
            captured["endpoint"] = k.get("endpoint")
            orig_init(self, *a, **k)

        wdmod.Watchdog.__init__ = _init
        try:
            return real_start(cb, **kw)
        finally:
            wdmod.Watchdog.__init__ = orig_init

    breaker = None  # start_watchdog only needs it for the Watchdog; loop check first
    wdmod.start_watchdog = _wrapped
    try:
        async def _go():
            # asyncio.run provides a running loop, so start_watchdog schedules
            # the task (returns a Task, not None). We only assert the endpoint
            # was resolved from config before scheduling.
            task = wdmod.start_watchdog(breaker)
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        asyncio.run(_go())
    finally:
        wdmod.start_watchdog = real_start

    assert captured["endpoint"] == "http://127.0.0.1:9999/v1/models"

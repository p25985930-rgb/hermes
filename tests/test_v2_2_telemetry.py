"""Phase 5 (v2.2) telemetry loop tests for hermes_routing.

Covers:
  * SyncTelemetry initialization + success/failure recording.
  * get_telemetry_metrics() aggregation over sync-written rows.
  * api_request_error_hook / post_api_request_hook writing into the
    synchronous telemetry store.

Pure-sync and run against a temp SQLite db so they never touch WAL files
that ship in the repo and never require an event loop.
"""
import sys
import tempfile
from pathlib import Path

import pytest

plugin_dir = Path(__file__).parent.parent
sys.path.insert(0, str(plugin_dir))

from hermes_routing import adapter  # noqa: E402
from hermes_routing.telemetry import (  # noqa: E402
    SyncTelemetry,
    get_telemetry_metrics,
)


@pytest.fixture
def temp_db():
    """Create a temp telemetry.db path and a fresh SyncTelemetry for it."""
    tmp = Path(tempfile.mkdtemp())
    db_path = str(tmp / "telemetry.db")
    yield db_path, tmp
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)


class TestSyncTelemetry:
    def test_initializes_and_creates_table(self, temp_db):
        db_path, _ = temp_db
        t = SyncTelemetry(db_path)
        # Table must exist after init.
        import sqlite3

        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='telemetry'"
            ).fetchall()
        assert rows, "telemetry table should be created on init"

    def test_records_success(self, temp_db):
        db_path, _ = temp_db
        t = SyncTelemetry(db_path)
        t.record_success(
            provider="local",
            model="llama3.2",
            route="chat",
            latency_ms=42,
            tokens_in=100,
            tokens_out=50,
            cost_usd=0.001,
        )
        m = get_telemetry_metrics(db_path)
        assert m["total_requests"] == 1
        assert m["successful_requests"] == 1
        assert m["failed_requests"] == 0
        assert m["total_tokens_in"] == 100
        assert m["total_tokens_out"] == 50
        assert m["by_provider"]["local"]["requests"] == 1

    def test_records_failure(self, temp_db):
        db_path, _ = temp_db
        t = SyncTelemetry(db_path)
        t.record_failure(
            provider="local",
            model="llama3.2",
            route="chat",
            latency_ms=10,
            error="timeout",
        )
        m = get_telemetry_metrics(db_path)
        assert m["total_requests"] == 1
        assert m["successful_requests"] == 0
        assert m["failed_requests"] == 1
        assert m["by_provider"]["local"]["requests"] == 1

    def test_success_and_failure_aggregate(self, temp_db):
        db_path, _ = temp_db
        t = SyncTelemetry(db_path)
        t.record_success(provider="local", route="chat", tokens_in=10, tokens_out=5)
        t.record_failure(provider="openai", route="code", error="500")
        t.record_success(provider="local", route="chat", tokens_in=20, tokens_out=8)
        m = get_telemetry_metrics(db_path)
        assert m["total_requests"] == 3
        assert m["successful_requests"] == 2
        assert m["failed_requests"] == 1
        assert m["total_tokens_in"] == 30
        assert m["total_tokens_out"] == 13
        assert set(m["by_provider"].keys()) == {"local", "openai"}
        assert set(m["by_route"].keys()) == {"chat", "code"}
        # No hedge wins were recorded on the sync path.
        assert m["hedge"]["wins"] == 0
        assert m["hedge"]["attempts"] == 3
        assert m["hedge"]["win_rate"] == 0.0

    def test_empty_db_metrics(self, temp_db):
        db_path, _ = temp_db
        t = SyncTelemetry(db_path)
        m = get_telemetry_metrics(db_path)
        assert m["total_requests"] == 0
        assert m["by_provider"] == {}
        assert m["by_route"] == {}


class TestAdapterHooksTelemetry:
    """Exercise the real adapter feedback hooks, asserting they write telemetry.

    Reuses the same temp-config fixture shape as test_adapter_steps.py so the
    plugin core (and thus _require_router()) is genuinely initialized.
    """

    @pytest.fixture
    def built_adapter(self, temp_db):
        db_path, tmp = temp_db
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
            "circuit_breaker:\n"
            "  failure_threshold: 5\n"
            "  success_threshold: 2\n"
            "  timeout_seconds: 30.0\n"
            "  half_open_max_calls: 3\n"
            "telemetry:\n"
            "  enabled: true\n"
            "  db_path: " + db_path + "\n"
            "  retention_days: 30\n"
            "  batch_size: 100\n"
            "  flush_interval_seconds: 5.0\n"
            "budgets:\n"
            "  chat:\n"
            "    daily_limit_usd: 10.0\n"
            "    monthly_limit_usd: 100.0\n"
            "    alert_threshold_pct: 0.8\n",
            encoding="utf-8",
        )

        from hermes_routing.config import RouteConfig

        cfg = RouteConfig(yaml_path)
        import hermes_routing.config as cfgmod

        cfgmod._config = cfg

        # Reset module caches and build the plugin core.
        adapter._plugin = None
        adapter._router = None
        adapter._last_decision = None
        adapter._sync_telemetry = None
        plugin = adapter._get_plugin()

        yield plugin, db_path

        adapter._plugin = None
        adapter._router = None
        adapter._last_decision = None
        adapter._sync_telemetry = None
        cfgmod._config = None

    def test_post_hook_writes_success_telemetry(self, built_adapter):
        plugin, db_path = built_adapter
        adapter._last_decision = {
            "provider": "local",
            "model": "llama3.2",
            "base_url": "",
            "route": "chat",
        }
        adapter.post_api_request_hook(
            usage={"prompt_tokens": 1000, "completion_tokens": 500},
            model="llama3.2",
            provider="local",
        )
        m = get_telemetry_metrics(db_path)
        assert m["total_requests"] == 1
        assert m["successful_requests"] == 1
        assert m["total_tokens_in"] == 1000
        assert m["total_tokens_out"] == 500

    def test_error_hook_writes_failure_telemetry(self, built_adapter):
        plugin, db_path = built_adapter
        adapter._last_decision = {
            "provider": "local",
            "model": "llama3.2",
            "base_url": "",
            "route": "chat",
        }
        adapter.api_request_error_hook(
            error={"message": "timeout"}, provider="local"
        )
        m = get_telemetry_metrics(db_path)
        assert m["total_requests"] == 1
        assert m["failed_requests"] == 1
        assert m["by_provider"]["local"]["requests"] == 1

    def test_hooks_aggregate_into_one_store(self, built_adapter):
        plugin, db_path = built_adapter
        adapter._last_decision = {
            "provider": "local",
            "model": "llama3.2",
            "base_url": "",
            "route": "chat",
        }
        adapter.post_api_request_hook(
            usage={"prompt_tokens": 10, "completion_tokens": 5},
            model="llama3.2",
            provider="local",
        )
        adapter.api_request_error_hook(
            error={"message": "500"}, provider="local"
        )
        m = get_telemetry_metrics(db_path)
        assert m["total_requests"] == 2
        assert m["successful_requests"] == 1
        assert m["failed_requests"] == 1
        assert m["by_provider"]["local"]["requests"] == 2

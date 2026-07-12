"""
Tests for the Phase 1.1 read-only diagnostic status tool.

These tests assert the tool's safety contract: it never mutates the databases
it inspects, it fails gracefully when a DB is missing, and it reports the
required fields. All DBs are seeded in a tmp_path; nothing under the repo's
real data dir is touched.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL = REPO_ROOT / "scripts" / "diagnostic_status.py"


SCHEMA_CIRCUIT = """
CREATE TABLE circuit_breakers (
    provider TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    failures INTEGER DEFAULT 0,
    successes INTEGER DEFAULT 0,
    last_failure REAL,
    last_success REAL,
    consecutive_failures INTEGER DEFAULT 0,
    consecutive_successes INTEGER DEFAULT 0,
    half_open_probes INTEGER DEFAULT 0,
    updated_at REAL NOT NULL
);
"""

SCHEMA_BUDGET = """
CREATE TABLE budget_spending (
    route TEXT PRIMARY KEY,
    daily_spent REAL DEFAULT 0,
    monthly_spent REAL DEFAULT 0,
    last_daily_reset REAL DEFAULT 0,
    last_monthly_reset REAL DEFAULT 0,
    updated_at REAL NOT NULL
);
"""

SCHEMA_TELEMETRY = """
CREATE TABLE telemetry (
    id TEXT PRIMARY KEY,
    timestamp REAL NOT NULL,
    route TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    success INTEGER NOT NULL,
    error TEXT,
    policy TEXT NOT NULL,
    hedge_triggered INTEGER NOT NULL,
    fallback_used INTEGER NOT NULL,
    circuit_open INTEGER NOT NULL,
    metadata TEXT,
    feedback_rating INTEGER,
    feedback_notes TEXT,
    created_at REAL NOT NULL
);
"""


def _seed_circuit(db: Path) -> None:
    with sqlite3.connect(db) as conn:
        conn.executescript(SCHEMA_CIRCUIT)
        conn.execute(
            "INSERT INTO circuit_breakers "
            "(provider, state, failures, successes, updated_at) VALUES (?,?,?,?,?)",
            ("openai", "closed", 3, 120, 1_700_000_000.0),
        )
        conn.execute(
            "INSERT INTO circuit_breakers "
            "(provider, state, failures, successes, updated_at) VALUES (?,?,?,?,?)",
            ("anthropic", "open", 9, 2, 1_700_000_500.0),
        )


def _seed_budget(db: Path) -> None:
    with sqlite3.connect(db) as conn:
        conn.executescript(SCHEMA_BUDGET)
        conn.execute(
            "INSERT INTO budget_spending "
            "(route, daily_spent, monthly_spent, updated_at) VALUES (?,?,?,?)",
            ("chat", 0.42, 12.75, 1_700_000_000.0),
        )


def _seed_telemetry(db: Path) -> None:
    with sqlite3.connect(db) as conn:
        conn.executescript(SCHEMA_TELEMETRY)
        base = dict(
            timestamp=1.7e9,
            route="chat",
            model="gpt-4o",
            latency_ms=123,
            tokens_in=10,
            tokens_out=20,
            cost_usd=0.001,
            success=1,
            error=None,
            policy="cost",
            hedge_triggered=0,
            fallback_used=0,
            circuit_open=0,
            metadata=None,
            feedback_rating=None,
            feedback_notes=None,
            created_at=1.7e9,
        )
        for i in range(5):
            conn.execute(
                "INSERT INTO telemetry "
                "(id, timestamp, route, provider, model, latency_ms, tokens_in, "
                "tokens_out, cost_usd, success, error, policy, hedge_triggered, "
                "fallback_used, circuit_open, metadata, feedback_rating, "
                "feedback_notes, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (f"rec-{i}", base["timestamp"], base["route"], "openai", base["model"],
                 base["latency_ms"], base["tokens_in"], base["tokens_out"],
                 base["cost_usd"], base["success"], base["error"], base["policy"],
                 base["hedge_triggered"], base["fallback_used"], base["circuit_open"],
                 base["metadata"], base["feedback_rating"], base["feedback_notes"],
                 base["created_at"]),
            )
        # one anthropic record
        conn.execute(
            "INSERT INTO telemetry "
            "(id, timestamp, route, provider, model, latency_ms, tokens_in, "
            "tokens_out, cost_usd, success, error, policy, hedge_triggered, "
            "fallback_used, circuit_open, metadata, feedback_rating, "
            "feedback_notes, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("rec-anthropic", base["timestamp"], base["route"], "anthropic", "claude-3",
             base["latency_ms"], base["tokens_in"], base["tokens_out"], base["cost_usd"],
             base["success"], base["error"], base["policy"], base["hedge_triggered"],
             base["fallback_used"], base["circuit_open"], base["metadata"],
             base["feedback_rating"], base["feedback_notes"], base["created_at"]),
        )


def _run_tool(data_dir: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(TOOL), "--data-dir", str(data_dir), *extra]
    return subprocess.run(cmd, capture_output=True, text=True)


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def test_seed_and_output_fields(tmp_path: Path) -> None:
    """Seed all three DBs, run the tool, assert the required fields appear."""
    _seed_circuit(tmp_path / "circuit_breaker.db")
    _seed_budget(tmp_path / "budgets.db")
    _seed_telemetry(tmp_path / "telemetry.db")

    result = _run_tool(tmp_path)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "openai" in out
    assert "anthropic" in out
    assert "closed" in out
    assert "open" in out
    assert "chat" in out  # budget route section
    assert "Telemetry total records: 6" in out


def test_databases_unchanged_after_run(tmp_path: Path) -> None:
    """The tool must not mutate any of the three databases."""
    cb = tmp_path / "circuit_breaker.db"
    bd = tmp_path / "budgets.db"
    tm = tmp_path / "telemetry.db"
    _seed_circuit(cb)
    _seed_budget(bd)
    _seed_telemetry(tm)

    before = {p: _sha1(p) for p in (cb, bd, tm)}
    # Run twice to be sure (idempotent read-only behaviour).
    for _ in range(2):
        result = _run_tool(tmp_path)
        assert result.returncode == 0, result.stderr
    after = {p: _sha1(p) for p in (cb, bd, tm)}
    assert before == after, "database bytes changed after diagnostic run"


def test_missing_db_fails_gracefully(tmp_path: Path) -> None:
    """Missing DB files must not crash; tool exits 2 with MISSING reported."""
    # Only seed telemetry; leave circuit + budget absent.
    _seed_telemetry(tmp_path / "telemetry.db")

    result = _run_tool(tmp_path)
    assert result.returncode == 2, result.stdout
    assert "MISSING" in result.stdout
    assert "circuit_breaker" in result.stdout
    assert "budgets" in result.stdout
    assert "Traceback" not in result.stderr
    assert "Traceback" not in result.stdout


def test_json_mode_contains_required_keys(tmp_path: Path) -> None:
    _seed_circuit(tmp_path / "circuit_breaker.db")
    _seed_telemetry(tmp_path / "telemetry.db")
    # budget missing on purpose to also exercise degraded + JSON together.

    result = _run_tool(tmp_path, "--json")
    assert result.returncode == 2, result.stdout
    payload = json.loads(result.stdout)
    assert "providers" in payload
    assert "databases" in payload
    assert "telemetry_total" in payload
    assert "snapshot_ts" in payload
    # degraded because budget DB is missing
    assert payload["degraded"] is True
    # provider entries carry required fields
    names = {p["provider"] for p in payload["providers"]}
    assert "openai" in names
    for p in payload["providers"]:
        for k in ("circuit_state", "failures", "successes", "telemetry_count"):
            assert k in p, f"missing {k} in provider record"
    assert payload["databases"]["budgets"]["status"] == "missing"


def test_all_missing_is_graceful(tmp_path: Path) -> None:
    """All three missing: still graceful, exit 2, no traceback."""
    result = _run_tool(tmp_path)
    assert result.returncode == 2, result.stdout
    assert "No providers found" in result.stdout
    assert "MISSING" in result.stdout
    assert "Traceback" not in result.stderr


def test_readonly_cannot_mutate_via_uri(tmp_path: Path) -> None:
    """Directly verify the read-only URI mode rejects writes (defence in depth)."""
    db = tmp_path / "ro_test.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE t (id INTEGER)")
        conn.execute("INSERT INTO t VALUES (1)")
    uri = f"file:{db}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO t VALUES (2)")

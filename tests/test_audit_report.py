"""
Tests for scripts/audit_report.py (Phase 1.2 health certificate exporter).

Focus areas required by the task:
  * schema validation
  * missing evidence handling
  * failed invariant simulation
  * frozen file modification detection

The tool must remain read-only and never import hermes_routing. These tests
verify the aggregation logic by monkeypatching the evidence gatherers.
"""
import importlib.util
import json
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "audit_report.py"

spec = importlib.util.spec_from_file_location("audit_report", SCRIPT)
audit_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_report)

# Guard: the source must never contain an actual import of the runtime package.
# (We cannot reliably check sys.modules because other tests in the session may
# have already imported hermes_routing; a static scan is deterministic. We use
# a line-anchored regex so prose like "Does NOT import hermes_routing" is fine.)
import re as _re
_src = SCRIPT.read_text(encoding="utf-8")
assert not _re.search(r"(?:^|\n)\s*(?:import|from)\s+hermes_routing\b", _src), \
    "audit_report must not import hermes_routing"


FROZEN_KEYS = [
    "timestamp", "commit_hash", "version", "invariant_status",
    "frozen_file_status", "test_count", "wheel_status",
    "entry_point_status", "warnings", "overall",
]


# ── fixtures: canned evidence ────────────────────────────────────────────────


def _good_invariants(repo):
    return {"status": "pass", "violations": [], "raw": ""}


def _good_git(repo):
    return {"available": True, "commit_hash": "deadbeef", "commit_short": "deadbeef",
            "branch": "master", "frozen_status": "clean", "frozen_modified": []}


def _good_pytest(repo):
    return {"status": "pass", "passed": 65, "failed": 0, "deselected": 1, "total": 65, "raw": ""}


def _good_wheel(repo):
    return {"wheel_status": "installed", "wheel_version": "1.0.0",
            "entry_point_status": "ok", "entry_points_installed": {
                "hermes.plugins": {"routing": "hermes_routing.plugin:HermesRoutingPlugin"},
                "hermes_agent.plugins": {"hermes_routing": "hermes_routing.adapter"}},
            "source_vs_installed": "match"}


def _good_diagnostic(repo, data_dir=None):
    return {"status": "ok", "provider_count": 2, "telemetry_total": 10,
            "db_status": {"circuit_breaker": "ok", "budgets": "ok", "telemetry": "ok"},
            "raw": "{}"}


@mock.patch.object(audit_report, "run_invariants", _good_invariants)
@mock.patch.object(audit_report, "get_git_state", _good_git)
@mock.patch.object(audit_report, "run_pytest", _good_pytest)
@mock.patch.object(audit_report, "check_wheel_and_entry_points", _good_wheel)
@mock.patch.object(audit_report, "run_diagnostic", _good_diagnostic)
def test_healthy_certificate_schema():
    cert = audit_report.build_certificate(ROOT)
    errors = audit_report.validate_certificate(cert)
    assert errors == [], f"schema errors: {errors}"
    for k in FROZEN_KEYS:
        assert k in cert
    assert cert["overall"] == "HEALTHY"
    assert cert["invariant_status"] == "pass"
    assert cert["frozen_file_status"] == "clean"
    assert cert["test_count"] == 65
    assert cert["wheel_status"] == "installed"
    assert cert["entry_point_status"] == "ok"
    assert cert["warnings"] == []


def test_validate_certificate_catches_bad_enum():
    cert = audit_report.build_certificate.__wrapped__ if hasattr(
        audit_report.build_certificate, "__wrapped__") else None
    # Build a baseline good cert then corrupt a field.
    with mock.patch.object(audit_report, "run_invariants", _good_invariants), \
         mock.patch.object(audit_report, "get_git_state", _good_git), \
         mock.patch.object(audit_report, "run_pytest", _good_pytest), \
         mock.patch.object(audit_report, "check_wheel_and_entry_points", _good_wheel), \
         mock.patch.object(audit_report, "run_diagnostic", _good_diagnostic):
        cert = audit_report.build_certificate(ROOT)
    cert["invariant_status"] = "bogus"
    cert["overall"] = "WEIRD"
    errors = audit_report.validate_certificate(cert)
    assert any("invariant_status invalid" in e for e in errors)
    assert any("overall invalid" in e for e in errors)


def test_validate_certificate_catches_missing_key():
    with mock.patch.object(audit_report, "run_invariants", _good_invariants), \
         mock.patch.object(audit_report, "get_git_state", _good_git), \
         mock.patch.object(audit_report, "run_pytest", _good_pytest), \
         mock.patch.object(audit_report, "check_wheel_and_entry_points", _good_wheel), \
         mock.patch.object(audit_report, "run_diagnostic", _good_diagnostic):
        cert = audit_report.build_certificate(ROOT)
    del cert["warnings"]
    errors = audit_report.validate_certificate(cert)
    assert any("missing key" in e for e in errors)


# ── missing evidence handling ────────────────────────────────────────────────


@mock.patch.object(audit_report, "run_invariants",
                   lambda r: {"status": "missing", "violations": [], "raw": "n/a"})
@mock.patch.object(audit_report, "get_git_state",
                   lambda r: {"available": False, "commit_hash": None, "commit_short": None,
                              "branch": None, "frozen_status": "missing", "frozen_modified": []})
@mock.patch.object(audit_report, "run_pytest",
                   lambda r: {"status": "missing", "passed": 0, "failed": 0,
                              "deselected": 0, "total": 0, "raw": "n/a"})
@mock.patch.object(audit_report, "check_wheel_and_entry_points",
                   lambda r: {"wheel_status": "missing", "wheel_version": None,
                              "entry_point_status": "missing",
                              "entry_points_installed": {}, "source_vs_installed": "match"})
@mock.patch.object(audit_report, "run_diagnostic",
                   lambda r, d: {"status": "missing", "provider_count": 0,
                                 "telemetry_total": 0, "db_status": {}, "raw": "n/a"})
def test_missing_evidence_is_degraded_not_crash():
    cert = audit_report.build_certificate(ROOT)
    errors = audit_report.validate_certificate(cert)
    assert errors == [], f"schema errors: {errors}"
    assert cert["overall"] == "DEGRADED"
    assert cert["commit_hash"] is None
    assert cert["invariant_status"] == "missing"
    assert cert["frozen_file_status"] == "missing"
    assert cert["wheel_status"] == "missing"
    # Warnings must explain the missing evidence.
    assert any("invariant audit" in w for w in cert["warnings"])
    assert any("wheel" in w for w in cert["warnings"])


# ── failed invariant simulation ──────────────────────────────────────────────


@mock.patch.object(audit_report, "run_invariants",
                   lambda r: {"status": "fail",
                              "violations": ["adapter injects base_url into request kwargs"],
                              "raw": "INVARIANT VIOLATIONS\n  - adapter injects base_url"})
@mock.patch.object(audit_report, "get_git_state", _good_git)
@mock.patch.object(audit_report, "run_pytest", _good_pytest)
@mock.patch.object(audit_report, "check_wheel_and_entry_points", _good_wheel)
@mock.patch.object(audit_report, "run_diagnostic", _good_diagnostic)
def test_failed_invariant_yields_fail():
    cert = audit_report.build_certificate(ROOT)
    errors = audit_report.validate_certificate(cert)
    assert errors == [], f"schema errors: {errors}"
    assert cert["invariant_status"] == "fail"
    assert cert["overall"] == "FAIL"
    assert cert["invariant_violations"]
    assert any("invariant violation" in w for w in cert["warnings"])


# ── frozen file modification detection ───────────────────────────────────────


@mock.patch.object(audit_report, "run_invariants", _good_invariants)
@mock.patch.object(audit_report, "get_git_state",
                   lambda r: {"available": True, "commit_hash": "abc123", "commit_short": "abc123",
                              "branch": "master", "frozen_status": "modified",
                              "frozen_modified": ["router.py", "models.py"]})
@mock.patch.object(audit_report, "run_pytest", _good_pytest)
@mock.patch.object(audit_report, "check_wheel_and_entry_points", _good_wheel)
@mock.patch.object(audit_report, "run_diagnostic", _good_diagnostic)
def test_frozen_modification_yields_fail():
    cert = audit_report.build_certificate(ROOT)
    errors = audit_report.validate_certificate(cert)
    assert errors == [], f"schema errors: {errors}"
    assert cert["frozen_file_status"] == "modified"
    assert set(cert["frozen_files_modified"]) == {"router.py", "models.py"}
    assert cert["overall"] == "FAIL"
    assert any("Frozen files modified" in w for w in cert["warnings"])


def test_git_status_detects_real_modification(tmp_path):
    """
    Real git check on a throwaway repo: after modifying a frozen file, the
    gatherer must report frozen_status == 'modified'. This guards the actual
    detection path (not just the monkeypatched logic).
    """
    repo = tmp_path / "proj"
    repo.mkdir()
    for fn in audit_report.ALL_FROZEN:
        (repo / fn).write_text("# frozen\n", encoding="utf-8")
    (repo / "free.py").write_text("# free\n", encoding="utf-8")
    subprocess = __import__("subprocess")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

    # Clean state first.
    state = audit_report.get_git_state(repo)
    assert state["frozen_status"] == "clean", state

    # Now modify a frozen file and leave it uncommitted.
    (repo / "router.py").write_text("# frozen edited\n", encoding="utf-8")
    state = audit_report.get_git_state(repo)
    assert state["frozen_status"] == "modified"
    assert "router.py" in state["frozen_modified"]


def test_render_markdown_contains_sections():
    with mock.patch.object(audit_report, "run_invariants", _good_invariants), \
         mock.patch.object(audit_report, "get_git_state", _good_git), \
         mock.patch.object(audit_report, "run_pytest", _good_pytest), \
         mock.patch.object(audit_report, "check_wheel_and_entry_points", _good_wheel), \
         mock.patch.object(audit_report, "run_diagnostic", _good_diagnostic):
        cert = audit_report.build_certificate(ROOT)
    md = audit_report.render_markdown(cert)
    assert "# Hermes Routing — Health Certificate" in md
    assert "## Checks" in md
    assert cert["overall"] in md
    assert cert["commit_hash"] in md

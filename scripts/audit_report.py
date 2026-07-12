#!/usr/bin/env python3
"""
hermes_routing audit report exporter (Phase 1.2) — Hermes health certificate.

Generates a health certificate (audit_report.json + audit_report.md) by
aggregating EXISTING evidence from the project's other read-only tools:

  * audit_invariants.py   (static invariant audit)
  * diagnostic_status.py  (read-only DB inspector)
  * git state             (commit, branch, frozen-file status)
  * pytest                (test result)
  * wheel / entry points  (installed distribution metadata)

SAFETY — this tool is strictly read-only and inspects only:
  * source files via tomllib (pyproject version / entry points)
  * read-only subprocess invocations of the other read-only scripts
  * git metadata (no checkout / no mutation)
  * importlib.metadata — distribution metadata ONLY. It does NOT import
    hermes_routing, so no configuration is loaded, no providers are contacted,
    no API keys are read, no databases are touched, and no frozen files are
    modified.

It never:
  * imports hermes_routing
  * loads configuration
  * contacts any provider / OmniRoute
  * reads API keys or secrets
  * mutates databases
  * modifies frozen files

Usage
-----
  python scripts/audit_report.py [--repo DIR] [--data-dir DIR] [--out-dir DIR]
                                 [--no-pytest] [--json]

Exit codes (for CI):
  0  HEALTHY
  2  DEGRADED
  1  FAIL (or schema error)
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import re
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"

# Frozen files governed by the production freeze (must stay unchanged).
FROZEN_FILES = [
    "adapter.py", "router.py", "models.py", "provider_gateway.py",
    "circuit_breaker.py", "contract.py", "config.py", "plugin.py",
    "classifier.py", "telemetry.py", "__init__.py",
]
FROZEN_EXTRA = ["pyproject.toml", "router.yaml.example"]
ALL_FROZEN = FROZEN_FILES + FROZEN_EXTRA

EXPECTED_EPS = {
    "hermes.plugins": {"routing": "hermes_routing.plugin:HermesRoutingPlugin"},
    "hermes_agent.plugins": {"hermes_routing": "hermes_routing.adapter"},
}


# ── helpers ──────────────────────────────────────────────────────────────────


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _version_from_pyproject() -> str | None:
    try:
        data = tomllib.loads(_read_text(PYPROJECT))
        return str(data["project"]["version"])
    except Exception:
        return None


# ── evidence gatherers (each independently fails graceful) ───────────────────


def run_invariants(repo: Path) -> dict:
    """Run audit_invariants.py as a read-only subprocess."""
    script = repo / "scripts" / "audit_invariants.py"
    if not script.exists():
        return {"status": "missing", "violations": [], "raw": "audit_invariants.py not found"}
    try:
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(repo), capture_output=True, text=True,
        )
    except Exception as exc:  # pragma: no cover - defensive
        return {"status": "missing", "violations": [], "raw": f"could not run: {exc}"}
    raw = (proc.stdout or "") + (proc.stderr or "")
    violations: list[str] = []
    in_block = False
    for line in raw.splitlines():
        if line.strip().startswith("INVARIANT VIOLATIONS"):
            in_block = True
            continue
        if in_block:
            if line.strip().startswith("- "):
                violations.append(line.strip()[2:].strip())
            elif line.strip() == "":
                in_block = False
    status = "pass" if proc.returncode == 0 else "fail"
    return {"status": status, "violations": violations, "raw": raw.strip()}


def run_diagnostic(repo: Path, data_dir: Path) -> dict:
    """Run diagnostic_status.py --json as a read-only subprocess."""
    script = repo / "scripts" / "diagnostic_status.py"
    if not script.exists():
        return {"status": "missing", "provider_count": 0, "telemetry_total": 0,
                "db_status": {}, "raw": "diagnostic_status.py not found"}
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "--json", "--data-dir", str(data_dir)],
            cwd=str(repo), capture_output=True, text=True,
        )
    except Exception as exc:  # pragma: no cover - defensive
        return {"status": "missing", "provider_count": 0, "telemetry_total": 0,
                "db_status": {}, "raw": f"could not run: {exc}"}
    try:
        payload = json.loads(proc.stdout)
    except Exception:
        return {"status": "missing", "provider_count": 0, "telemetry_total": 0,
                "db_status": {}, "raw": (proc.stdout or proc.stderr).strip()}
    db_status = {k: v.get("status") for k, v in payload.get("databases", {}).items()}
    degraded = bool(payload.get("degraded"))
    return {
        "status": "degraded" if degraded else "ok",
        "provider_count": len(payload.get("providers", [])),
        "telemetry_total": payload.get("telemetry_total", 0),
        "db_status": db_status,
        "raw": proc.stdout,
    }


def _git(repo: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"git {' '.join(args)} failed")
    return proc.stdout.strip()


def get_git_state(repo: Path) -> dict:
    """Collect commit/branch and frozen-file modification status via git."""
    try:
        commit = _git(repo, ["rev-parse", "HEAD"])
        short = _git(repo, ["rev-parse", "--short", "HEAD"])
        branch = _git(repo, ["rev-parse", "--abbrev-ref", "HEAD"])
    except Exception as exc:
        return {"available": False, "error": str(exc), "commit_hash": None,
                "commit_short": None, "branch": None,
                "frozen_status": "missing", "frozen_modified": []}
    try:
        porcelain = _git(repo, ["status", "--porcelain", "--", *ALL_FROZEN])
    except Exception:
        porcelain = ""
    modified = []
    for line in porcelain.splitlines():
        # porcelain v1: "<XY> <path>" where XY are two status chars and a
        # single separating space. Use the first space as the delimiter so we
        # never mis-split quoted/rename paths (e.g. "R  old -> new").
        sp = line.find(" ")
        if sp <= 0:
            continue
        code = line[:sp]
        if not code.strip() or code.strip() == "??":
            continue
        path = line[sp + 1:].strip()
        # Unquote a git-quoted path if present (e.g. '"a b"').
        if path.startswith('"') and path.endswith('"'):
            path = path[1:-1].encode().decode("unicode_escape")
        base = path.split(" -> ")[-1]
        modified.append(base)
    return {"available": True, "commit_hash": commit, "commit_short": short,
            "branch": branch,
            "frozen_status": "modified" if modified else "clean",
            "frozen_modified": modified}


def run_pytest(repo: Path) -> dict:
    """Run pytest (network tests deselected) as a read-only subprocess."""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-m", "not network"],
            cwd=str(repo), capture_output=True, text=True,
        )
    except Exception as exc:  # pragma: no cover - defensive
        return {"status": "missing", "passed": 0, "failed": 0,
                "deselected": 0, "total": 0, "raw": f"could not run: {exc}"}
    out = proc.stdout
    passed = failed = deselected = 0
    m = re.search(r"(\d+)\s+passed", out)
    if m:
        passed = int(m.group(1))
    m = re.search(r"(\d+)\s+failed", out)
    if m:
        failed = int(m.group(1))
    m = re.search(r"(\d+)\s+deselected", out)
    if m:
        deselected = int(m.group(1))
    if proc.returncode == 0:
        status = "pass"
    elif failed > 0:
        status = "fail"
    else:
        status = "missing"
    return {"status": status, "passed": passed, "failed": failed,
            "deselected": deselected, "total": passed + failed, "raw": out.strip()}


def check_wheel_and_entry_points(repo: Path) -> dict:
    """
    Verify the installed wheel and entry points via importlib.metadata.

    Reads distribution metadata ONLY — never imports hermes_routing, so no
    config is loaded and no providers are contacted. Cross-checks source
    (pyproject) vs installed entry points to detect drift.
    """
    version_src = _version_from_pyproject()

    eps_src: dict = {}
    try:
        data = tomllib.loads(_read_text(PYPROJECT))
        eps_src = data["project"]["entry-points"]
    except Exception:
        eps_src = {}

    installed_version: str | None = None
    eps_installed: dict = {}
    try:
        md.distribution("hermes_routing")  # ensures dist exists
        installed_version = md.version("hermes_routing")
        for ep in md.entry_points(group="hermes.plugins"):
            eps_installed.setdefault("hermes.plugins", {})[ep.name] = ep.value
        for ep in md.entry_points(group="hermes_agent.plugins"):
            eps_installed.setdefault("hermes_agent.plugins", {})[ep.name] = ep.value
    except Exception:
        pass

    if installed_version is None:
        wheel_status = "missing"
    elif version_src is not None and installed_version != version_src:
        wheel_status = "drift"
    else:
        wheel_status = "installed"

    if not eps_installed:
        ep_status = "missing"
    else:
        ok = all(
            eps_installed.get(grp, {}).get(name) == val
            for grp, mapping in EXPECTED_EPS.items()
            for name, val in mapping.items()
        )
        ep_status = "ok" if ok else "mismatch"

    source_vs_installed = "match"
    if eps_src and eps_installed:
        if json.dumps(eps_src, sort_keys=True) != json.dumps(eps_installed, sort_keys=True):
            source_vs_installed = "drift"

    return {
        "wheel_status": wheel_status,
        "wheel_version": installed_version,
        "entry_point_status": ep_status,
        "entry_points_installed": eps_installed,
        "source_vs_installed": source_vs_installed,
    }


# ── composition ──────────────────────────────────────────────────────────────


def _derive_overall(invariants, git, pytest_res, wheel) -> str:
    if (invariants["status"] == "fail"
            or git.get("frozen_status") == "modified"
            or pytest_res["status"] == "fail"
            or wheel["entry_point_status"] == "mismatch"):
        return "FAIL"
    if (invariants["status"] == "missing"
            or git.get("frozen_status") == "missing"
            or pytest_res["status"] == "missing"
            or wheel["wheel_status"] in ("missing", "drift")
            or wheel["entry_point_status"] == "missing"
            or wheel["source_vs_installed"] == "drift"):
        return "DEGRADED"
    return "HEALTHY"


def build_certificate(repo: "Path | str", data_dir: "Path | str | None" = None,
                      run_pytest_flag: bool = True) -> dict:
    """Aggregate all evidence sources into the health certificate dict."""
    repo = Path(repo)
    data_dir = Path(data_dir) if data_dir else repo

    invariants = run_invariants(repo)
    diagnostic = run_diagnostic(repo, data_dir)
    git = get_git_state(repo)
    pytest_res = (
        run_pytest(repo)
        if run_pytest_flag else
        {"status": "missing", "passed": 0, "failed": 0,
         "deselected": 0, "total": 0, "raw": "skipped"}
    )
    wheel = check_wheel_and_entry_points(repo)
    version = _version_from_pyproject() or (wheel.get("wheel_version") or "unknown")

    warnings: list[str] = []
    if git.get("frozen_status") == "modified":
        warnings.append("Frozen files modified: " + ", ".join(git.get("frozen_modified", [])))
    if invariants["status"] == "fail":
        warnings.append(f"{len(invariants['violations'])} invariant violation(s)")
    if invariants["status"] == "missing":
        warnings.append("invariant audit could not run (missing/errored)")
    if diagnostic["status"] == "degraded":
        warnings.append("diagnostic degraded: one or more databases missing/unreadable")
    if diagnostic["status"] == "missing":
        warnings.append("diagnostic tool could not run")
    if pytest_res["status"] == "fail":
        warnings.append(f"{pytest_res['failed']} test(s) failed")
    if pytest_res["status"] == "missing":
        warnings.append("pytest could not run")
    if wheel["wheel_status"] == "missing":
        warnings.append("hermes_routing wheel not installed (version unknown)")
    if wheel["wheel_status"] == "drift":
        warnings.append(f"installed wheel version {wheel['wheel_version']} != source {version}")
    if wheel["entry_point_status"] == "mismatch":
        warnings.append("installed entry points do not match expected")
    if wheel["source_vs_installed"] == "drift":
        warnings.append("source entry points differ from installed wheel entry points")

    cert = {
        "tool": "audit_report",
        "schema_version": 1,
        "timestamp": _now_iso(),
        "repo": str(repo),
        "commit_hash": git.get("commit_hash"),
        "commit_short": git.get("commit_short"),
        "branch": git.get("branch"),
        "version": version,
        "invariant_status": invariants["status"],
        "invariant_violations": invariants["violations"],
        "frozen_file_status": git.get("frozen_status", "missing"),
        "frozen_files_modified": git.get("frozen_modified", []),
        "test_count": pytest_res["passed"],
        "test_status": pytest_res["status"],
        "test_failed": pytest_res["failed"],
        "test_deselected": pytest_res["deselected"],
        "wheel_status": wheel["wheel_status"],
        "wheel_version": wheel["wheel_version"],
        "entry_point_status": wheel["entry_point_status"],
        "entry_points": wheel["entry_points_installed"],
        "diagnostic_status": diagnostic["status"],
        "diagnostic_summary": {
            "provider_count": diagnostic["provider_count"],
            "telemetry_total": diagnostic["telemetry_total"],
            "db_status": diagnostic["db_status"],
        },
        "warnings": warnings,
        "overall": _derive_overall(invariants, git, pytest_res, wheel),
    }
    return cert


# ── schema validation ────────────────────────────────────────────────────────


def validate_certificate(cert: dict) -> list[str]:
    errors: list[str] = []
    required = [
        "timestamp", "commit_hash", "version", "invariant_status",
        "frozen_file_status", "test_count", "wheel_status",
        "entry_point_status", "warnings", "overall",
    ]
    for k in required:
        if k not in cert:
            errors.append(f"missing key: {k}")
    enums = {
        "invariant_status": ("pass", "fail", "missing"),
        "frozen_file_status": ("clean", "modified", "missing"),
        "wheel_status": ("installed", "missing", "drift"),
        "entry_point_status": ("ok", "mismatch", "missing"),
        "overall": ("HEALTHY", "DEGRADED", "FAIL"),
    }
    for key, allowed in enums.items():
        if key in cert and cert[key] not in allowed:
            errors.append(f"{key} invalid: {cert[key]!r}")
    if "test_count" in cert and not isinstance(cert["test_count"], int):
        errors.append("test_count not int")
    if "warnings" in cert and not isinstance(cert["warnings"], list):
        errors.append("warnings not list")
    return errors


# ── rendering ────────────────────────────────────────────────────────────────


def render_markdown(cert: dict) -> str:
    L: list[str] = []
    L.append("# Hermes Routing — Health Certificate")
    L.append("")
    L.append(f"- **Generated:** {cert['timestamp']}")
    L.append(f"- **Overall:** {cert['overall']}")
    L.append(f"- **Commit:** {cert['commit_hash']} (`{cert['commit_short']}`, {cert['branch']})")
    L.append(f"- **Version:** {cert['version']}")
    L.append("")
    L.append("## Checks")
    L.append("")
    L.append("| Check | Status | Detail |")
    L.append("| --- | --- | --- |")
    L.append(f"| Invariants | {cert['invariant_status']} | {len(cert['invariant_violations'])} violation(s) |")
    L.append(f"| Frozen files | {cert['frozen_file_status']} | {', '.join(cert['frozen_files_modified']) or 'none'} |")
    L.append(f"| Tests | {cert['test_status']} | {cert['test_count']} passed, "
             f"{cert['test_failed']} failed, {cert['test_deselected']} deselected |")
    L.append(f"| Wheel | {cert['wheel_status']} | {cert['wheel_version'] or 'n/a'} |")
    L.append(f"| Entry points | {cert['entry_point_status']} | "
             f"source-vs-installed: {cert.get('entry_points') and 'checked'} |")
    L.append(f"| Diagnostic | {cert['diagnostic_status']} | "
             f"providers={cert['diagnostic_summary']['provider_count']}, "
             f"telemetry={cert['diagnostic_summary']['telemetry_total']} |")
    L.append("")
    if cert["invariant_violations"]:
        L.append("### Invariant violations")
        for v in cert["invariant_violations"]:
            L.append(f"- {v}")
        L.append("")
    if cert["warnings"]:
        L.append("## Warnings")
        for w in cert["warnings"]:
            L.append(f"- {w}")
        L.append("")
    L.append("---")
    L.append("_Generated by scripts/audit_report.py — read-only evidence aggregation. "
             "Does not import hermes_routing, load config, contact providers, read "
             "secrets, mutate databases, or modify frozen files._")
    return "\n".join(L)


# ── CLI ──────────────────────────────────────────────────────────────────────


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Hermes health certificate (read-only)."
    )
    parser.add_argument("--repo", default=str(ROOT), help="Repo root (default: plugin root)")
    parser.add_argument("--data-dir", default=None,
                        help="Dir holding *.db for diagnostic (default: repo)")
    parser.add_argument("--out-dir", default=".", help="Where to write audit_report.{json,md}")
    parser.add_argument("--no-pytest", action="store_true", help="Skip running pytest")
    parser.add_argument("--json", action="store_true", help="Also print certificate JSON to stdout")
    args = parser.parse_args(argv)

    cert = build_certificate(args.repo, args.data_dir, run_pytest_flag=not args.no_pytest)
    errors = validate_certificate(cert)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit_report.json").write_text(
        json.dumps(cert, indent=2, default=str), encoding="utf-8")
    (out_dir / "audit_report.md").write_text(render_markdown(cert), encoding="utf-8")

    if args.json:
        print(json.dumps(cert, indent=2, default=str))
    print(f"audit_report: overall={cert['overall']} | written to {out_dir}/audit_report.{{json,md}}")
    if errors:
        print("SCHEMA ERRORS: " + "; ".join(errors), file=sys.stderr)
        return 1
    return 0 if cert["overall"] == "HEALTHY" else (2 if cert["overall"] == "DEGRADED" else 1)


if __name__ == "__main__":
    sys.exit(main())

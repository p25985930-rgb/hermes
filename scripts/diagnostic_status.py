#!/usr/bin/env python3
"""
hermes_routing diagnostic status tool (Phase 1.1) — READ-ONLY inspector.

Inspects the three SQLite stores used by hermes_routing and prints a status
report. It is designed to be 100% side-effect free:

  * Opens every database with the SQLite read-only URI (`mode=ro`), so even a
    bug in this script cannot mutate the backing files.
  * Does NOT import the hermes_routing package, so it never loads configuration,
    never initialises providers, never calls OmniRoute, and never touches the
    routing decision path.
  * Issues no INSERT / UPDATE / DELETE and creates no tables.

Databases inspected
-------------------
  circuit_breaker.db  -> circuit_breakers(provider, state, failures, successes, ...)
  budgets.db          -> budget_spending(route, daily_spent, monthly_spent, ...)
  telemetry.db        -> telemetry(id, provider, ...)

IMPORTANT SCHEMA NOTE
---------------------
In the source code, budgets are keyed by ROUTE (budget_spending.route is the
PRIMARY KEY), not by provider. There is no provider->budget mapping in the
schema. This tool therefore reports budget state as its own section (per route)
and, for the per-provider table, only shows a budget figure when a route name
happens to equal the provider name. It does NOT fabricate per-provider budgets.

Usage
-----
  python scripts/diagnostic_status.py [--data-dir DIR]
                                      [--circuit PATH] [--budget PATH] [--telemetry PATH]
                                      [--json]

Exit codes
----------
  0  all requested databases opened and reported
  2  one or more databases missing or unreadable (degraded but graceful output)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone

# Column widths for the human-readable table.
_COLS = {
    "provider": 22,
    "state": 12,
    "failures": 10,
    "successes": 11,
    "budget": 24,
    "telemetry": 11,
    "updated": 20,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _open_readonly(path: str) -> tuple[str, "sqlite3.Connection | None", str]:
    """
    Open a SQLite database read-only.

    Returns (status, conn, detail) where status is one of:
      'ok'      -> conn is a live read-only connection
      'missing' -> file does not exist (conn is None)
      'error'   -> sqlite error (conn is None); detail holds the message
    """
    if not os.path.exists(path):
        return "missing", None, f"file not found: {path}"
    try:
        uri = f"file:{path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        # Sanity probe: ensure it is a valid SQLite file we can query.
        conn.execute("SELECT 1")
        return "ok", conn, ""
    except sqlite3.Error as exc:  # pragma: no cover - defensive
        return "error", None, str(exc)


def _fmt_float(value) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _read_circuit(conn: "sqlite3.Connection") -> dict:
    rows = conn.execute(
        "SELECT provider, state, failures, successes, updated_at "
        "FROM circuit_breakers"
    ).fetchall()
    out: dict[str, dict] = {}
    for r in rows:
        out[r["provider"]] = {
            "state": r["state"],
            "failures": r["failures"],
            "successes": r["successes"],
            "updated_at": r["updated_at"],
        }
    return out


def _read_budgets(conn: "sqlite3.Connection") -> dict:
    rows = conn.execute(
        "SELECT route, daily_spent, monthly_spent FROM budget_spending"
    ).fetchall()
    out: dict[str, dict] = {}
    for r in rows:
        out[r["route"]] = {
            "daily_spent": r["daily_spent"],
            "monthly_spent": r["monthly_spent"],
        }
    return out


def _read_telemetry(conn: "sqlite3.Connection") -> tuple[int, dict]:
    total = conn.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0]
    rows = conn.execute(
        "SELECT provider, COUNT(*) AS cnt FROM telemetry GROUP BY provider"
    ).fetchall()
    per_provider = {r["provider"]: r["cnt"] for r in rows}
    return int(total), per_provider


def build_report(
    circuit_path: str, budget_path: str, telemetry_path: str
) -> dict:
    """
    Pure data-gathering function. Opens each DB read-only, never mutates.

    Returns a structured report dict. Missing/errored DBs are recorded under
    `databases` with status and do not raise.
    """
    report: dict = {
        "snapshot_ts": _now_iso(),
        "providers": [],
        "budgets": [],
        "telemetry_total": 0,
        "databases": {},
    }
    degraded = False

    c_status, c_conn, c_detail = _open_readonly(circuit_path)
    b_status, b_conn, b_detail = _open_readonly(budget_path)
    t_status, t_conn, t_detail = _open_readonly(telemetry_path)

    report["databases"]["circuit_breaker"] = {
        "path": circuit_path,
        "status": c_status,
        "detail": c_detail,
    }
    report["databases"]["budgets"] = {
        "path": budget_path,
        "status": b_status,
        "detail": b_detail,
    }
    report["databases"]["telemetry"] = {
        "path": telemetry_path,
        "status": t_status,
        "detail": t_detail,
    }
    if any(s != "ok" for s in (c_status, b_status, t_status)):
        degraded = True

    circuit = _read_circuit(c_conn) if c_conn else {}
    budgets = _read_budgets(b_conn) if b_conn else {}
    if t_conn:
        telemetry_total, telemetry_by_provider = _read_telemetry(t_conn)
    else:
        telemetry_total, telemetry_by_provider = 0, {}
    report["telemetry_total"] = telemetry_total

    # Budget section (route-keyed, surfaced as-is).
    for route, vals in sorted(budgets.items()):
        report["budgets"].append(
            {
                "route": route,
                "daily_spent": vals["daily_spent"],
                "monthly_spent": vals["monthly_spent"],
            }
        )

    # Provider union from circuit + telemetry.
    provider_names = sorted(set(circuit.keys()) | set(telemetry_by_provider.keys()))
    for name in provider_names:
        c = circuit.get(name, {})
        budget_for_provider = budgets.get(name)
        if budget_for_provider is not None:
            budget_state = (
                f"${_fmt_float(budget_for_provider['daily_spent'])} / "
                f"${_fmt_float(budget_for_provider['monthly_spent'])}"
            )
        else:
            budget_state = "n/a (route-keyed)"
        updated = c.get("updated_at") or 0
        report["providers"].append(
            {
                "provider": name,
                "circuit_state": c.get("state", "n/a"),
                "failures": c.get("failures", 0),
                "successes": c.get("successes", 0),
                "budget_state": budget_state,
                "telemetry_count": telemetry_by_provider.get(name, 0),
                "updated_at": (
                    datetime.fromtimestamp(updated, tz=timezone.utc)
                    .isoformat(timespec="seconds")
                    if updated
                    else "n/a"
                ),
            }
        )

    # Close read-only connections (best effort; never commits).
    for conn in (c_conn, b_conn, t_conn):
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:  # pragma: no cover - defensive
                pass

    report["degraded"] = degraded
    return report


def _render_human(report: dict) -> str:
    lines: list[str] = []
    lines.append("hermes_routing diagnostic status")
    lines.append(f"snapshot: {report['snapshot_ts']}")
    lines.append("")

    # Database availability summary.
    lines.append("Databases:")
    for key in ("circuit_breaker", "budgets", "telemetry"):
        db = report["databases"][key]
        if db["status"] == "ok":
            lines.append(f"  [OK]      {key}: {db['path']}")
        elif db["status"] == "missing":
            lines.append(f"  [MISSING] {key}: {db['path']}")
        else:
            lines.append(f"  [ERROR]   {key}: {db['detail']}")
    lines.append("")

    # Provider table.
    if report["providers"]:
        hdr = (
            f"{'PROVIDER':<{_COLS['provider']}}"
            f"{'STATE':<{_COLS['state']}}"
            f"{'FAILURES':<{_COLS['failures']}}"
            f"{'SUCCESSES':<{_COLS['successes']}}"
            f"{'BUDGET (daily/monthly)':<{_COLS['budget']}}"
            f"{'TELEMETRY':<{_COLS['telemetry']}}"
            f"{'UPDATED':<{_COLS['updated']}}"
        )
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for p in report["providers"]:
            lines.append(
                f"{p['provider']:<{_COLS['provider']}}"
                f"{str(p['circuit_state']):<{_COLS['state']}}"
                f"{str(p['failures']):<{_COLS['failures']}}"
                f"{str(p['successes']):<{_COLS['successes']}}"
                f"{str(p['budget_state']):<{_COLS['budget']}}"
                f"{str(p['telemetry_count']):<{_COLS['telemetry']}}"
                f"{str(p['updated_at']):<{_COLS['updated']}}"
            )
    else:
        lines.append("No providers found in circuit_breaker.db or telemetry.db.")

    # Budget section.
    lines.append("")
    lines.append("Budget state (route-keyed):")
    if report["budgets"]:
        for b in report["budgets"]:
            lines.append(
                f"  {b['route']:<22} daily=${_fmt_float(b['daily_spent'])} "
                f"monthly=${_fmt_float(b['monthly_spent'])}"
            )
    else:
        lines.append("  (no budget rows found)")

    lines.append("")
    lines.append(f"Telemetry total records: {report['telemetry_total']}")
    if report.get("degraded"):
        lines.append("")
        lines.append("WARNING: one or more databases were missing or unreadable.")
    return "\n".join(lines)


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only hermes_routing diagnostic status tool."
    )
    parser.add_argument("--data-dir", default=".", help="Directory holding the .db files")
    parser.add_argument("--circuit", default=None, help="Path to circuit_breaker.db")
    parser.add_argument("--budget", default=None, help="Path to budgets.db")
    parser.add_argument("--telemetry", default=None, help="Path to telemetry.db")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of a table")
    args = parser.parse_args(argv)

    data_dir = args.data_dir
    circuit_path = args.circuit or os.path.join(data_dir, "circuit_breaker.db")
    budget_path = args.budget or os.path.join(data_dir, "budgets.db")
    telemetry_path = args.telemetry or os.path.join(data_dir, "telemetry.db")

    try:
        report = build_report(circuit_path, budget_path, telemetry_path)
    except Exception as exc:  # pragma: no cover - defensive top-level guard
        # Last-resort graceful failure: never dump a raw traceback to the user.
        print(f"[ERROR] diagnostic failed: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(_render_human(report))

    return 2 if report.get("degraded") else 0


if __name__ == "__main__":
    sys.exit(main())

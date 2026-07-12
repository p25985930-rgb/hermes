# Diagnostic Status Tool (Phase 1.1)

Read-only operational inspector for `hermes_routing`. It reports the live
state of the three SQLite stores without ever mutating them, loading config,
initialising providers, calling OmniRoute, or touching the routing path.

## Location

    scripts/diagnostic_status.py

## Safety contract

- Opens every database with the SQLite **read-only URI** (`file:<path>?mode=ro`).
  Even a bug in this script cannot write to the backing files.
- Does **not** import the `hermes_routing` package → no config load, no provider
  init, no OmniRoute call, no routing decision.
- Issues no INSERT / UPDATE / DELETE and never creates tables.
- Writes nothing to `circuit_breaker.db`, `budgets.db`, or `telemetry.db`.

## Usage

    # Human-readable table, reading .db files from the data dir
    python scripts/diagnostic_status.py --data-dir /path/to/data

    # Explicit paths
    python scripts/diagnostic_status.py \
        --circuit /path/circuit_breaker.db \
        --budget  /path/budgets.db \
        --telemetry /path/telemetry.db

    # JSON output (machine-readable)
    python scripts/diagnostic_status.py --data-dir /path/to/data --json

## Output fields

Per provider:

- provider name
- circuit state (closed / open / half_open)
- failure count
- success count
- budget state (`$daily / $monthly`, or `n/a (route-keyed)`)
- telemetry record count
- last updated timestamp

Plus a budget section and a telemetry total record count.

## Exit codes

- `0`  all requested databases opened and reported
- `2`  one or more databases missing or unreadable (degraded but graceful)

## IMPORTANT: budget is route-keyed, not provider-keyed

In the source schema, `budgets.db` stores rows keyed by **route**
(`budget_spending.route` is the PRIMARY KEY). There is **no** provider → budget
mapping in the schema. This tool therefore:

- reports budgets as a separate ROUTE-keyed section; and
- only shows a per-provider budget figure when a route name happens to equal the
  provider name.

It does **not** fabricate a per-provider budget. If you need per-provider budget
breakdown, that requires a schema change in the frozen `router.py`
`BudgetTracker` and is out of scope for this read-only tool.

## Tests

    tests/test_diagnostic_status.py

Covers: seed temp DBs + field verification, databases unchanged before/after
(byte checksum), missing-DB graceful failure (exit 2, no traceback), JSON mode
required keys, and read-only URI write rejection (defence in depth).

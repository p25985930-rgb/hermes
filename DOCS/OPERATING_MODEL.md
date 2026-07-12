# Operating Model

## Hermes Layers

  Layer 1 — Runtime
    adapter / router / provider / circuit breaker

  Layer 2 — Protection
    invariants / tests / freeze rules

  Layer 3 — Observability
    diagnostic status / audit reports

  Layer 4 — Release
    safety gate / wheel verification

## Rule

  Higher layers MAY observe lower layers.
  Lower layers MUST NEVER depend on higher layers.

  ┌─────────────┐  observes  ┌─────────────┐
  │ Layer 4     │ ─────────► │ Layer 3     │
  │ Release     │            │ Observability│
  └─────────────┘            └─────────────┘
        │                          │
        ▼                          ▼
  ┌─────────────┐            ┌─────────────┐
  │ Layer 2     │ ─────────► │ Layer 1     │
  │ Protection  │            │ Runtime     │
  └─────────────┘            └─────────────┘

  Dependency direction is strictly downward. Dependencies only ever point
  toward lower layers (or stay within the same layer).

## Why

The architecture now has a clear separation between what runs, what protects,
what observes, and what releases. Capturing that explicitly prevents a future
"helpful" change that makes runtime (Layer 1) import the audit layer (Layer 3)
or diagnostics (Layer 3) — pulling observability/protection concerns into the
hot path and silently inverting the layering.

Concretely, this forbids patterns such as:
  - runtime importing `audit_report` / `diagnostic_status`
  - adapter/router depending on the safety gate or wheel verification
  - protection or observability becoming a hard runtime dependency

Enforcement today: static source-scan guards (see tests/test_audit_report.py,
which asserts `audit_report` never contains `import`/`from hermes_routing`).
This document states the intent; the guards hold the line.

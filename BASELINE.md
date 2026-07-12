# Hermes Routing — Production Baseline

This file is the canonical snapshot of the v1.0.0 production baseline. It is
documentation only; runtime/test files are NOT changed by maintaining it.

---

## Identity

| Field | Value |
|-------|-------|
| Current version | 1.0.0 |
| Baseline commit | `69a653d` (master) + controlled Phase 3 / 3.1 fix on `adapter.py` (documented, gate-verified) |
| Baseline tag | `v1.0.0` |
| Wheel version | `hermes_routing-1.0.0-py3-none-any.whl` (py3, none-any) |
| Wheel checksum source | regenerated from `python -m build --wheel` during Phase 3.1 |
| Rollback anchor (Phase 3.1) | tag `prechange-20260712-132544` → stash `5a98e77` (full tree incl. uncommitted Phase 3) |

## Supported Python versions

- Declared: `requires-python = ">=3.10"`.
- Classifiers: 3.10, 3.11, 3.12.
- Validated in this environment: CPython 3.11.15.

## Required (runtime) dependencies

- `httpx>=0.27.0`
- `pyyaml>=6.0`
- `pydantic>=2.0`

## Optional dependency groups

- `dev`: pytest>=7.4, pytest-asyncio>=0.21, pytest-cov>=4.1, black>=23.0, ruff>=0.1, mypy>=1.5
- `test`: pytest>=7.4, pytest-asyncio>=0.21, pytest-cov>=4.1, pytest-mock>=3.11

## Entry points (frozen — do not change without version bump)

| Group | Name | Target |
|-------|------|--------|
| `hermes.plugins` | `routing` | `hermes_routing.plugin:HermesRoutingPlugin` |
| `hermes_agent.plugins` | `hermes_routing` | `hermes_routing.adapter` (must expose `register(ctx)`) |

`hermes_agent.plugins -> hermes_routing.adapter` is the **real host contract**:
Hermes Agent calls `adapter.register(ctx)` to obtain the middleware + hooks.

## Runtime invariants (summary — full list in RUNTIME_INVARIANTS.md)

1. `adapter.py` is the only Hermes integration seam.
2. Never inject `base_url`/`api_key` into the OpenAI request kwargs.
3. `_routed_by_plugin` transient marker is popped before returning.
4. Streaming requests bypass routing unchanged.
5. Auto-model requests (`*auto*` in model) bypass routing unchanged.
6. `model_dump()` is always JSON-serializable.
7. Circuit-breaker async escape must not raise "event loop already running".
8. Fail-open is never simplified into silent failure.
9. `contract.py` is frozen (`DO NOT MODIFY` header).
10. `Router.decide()` is the sync oracle used by the adapter (not `route()`).
11. Provider error taxonomy preserved (500/429/timeout/conn/malformed).

## Frozen runtime files (read-only to autonomous edits without human approval)

These files are protected by DOCS/DO_NOT_BREAK.md. Any modification requires
explicit human approval + green safety gate + passing immunity suite.

- `adapter.py`            ← the ONLY Hermes integration seam (host contract)
- `plugin.py`             ← RouterPlugin entry point (hermes.plugins)
- `router.py`             ← routing engine, `decide()` sync oracle, `SyncBudget`
- `models.py`             ← all dataclasses + `model_dump()` serialization
- `circuit_breaker.py`    ← `CircuitBreaker` + `SyncCircuitBreaker` async escape
- `contract.py`           ← frozen public contract (`DO NOT MODIFY`)
- `provider_gateway.py`   ← only HTTP module; provider error taxonomy
- `config.py`             ← router.yaml loader (env expansion, hot reload)
- `classifier.py`         ← intention classification rules
- `telemetry.py`          ← telemetry store
- `__init__.py`           ← public exports / entry-point surface
- `pyproject.toml`        ← entry points, build, lint gates (HIGH RISK)
- `router.yaml.example`   ← shipped example config (HIGH RISK)

## Authorized (additive) directories

`tests/`, `DOCS/`, `scripts/` may be added to. They are NOT frozen at the file
level and are the correct place for new regression tests, reports, and tooling.

## Verification snapshot (baseline evidence)

- `pytest -m "not network"` → 93 passed, 1 deselected.
- `audit_invariants.py` → All static invariants OK.
- `test_immunity.py` → 18 passed.
- Wheel build/install/entry-point verify → PASS.

See DOCS/audit_report.md and DOCS/audit_report.json for the run-time-generated
evidence bundle (produced by `scripts/audit_report.py`, which does not import
the runtime or mutate frozen files).

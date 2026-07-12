# DO NOT BREAK — hermes_routing Immunity / Production Freeze

This document is the **permanent self-protection layer** for the `hermes_routing`
plugin. It was produced during PRODUCTION FREEZE / IMMUNITY HARDENING MODE.

It exists so that any future autonomous self-improvement change is blocked or
gated before it can silently break the Hermes integration seam.

---

## A) Files protected from autonomous modification

The entire package is **frozen**. Only the `tests/`, `DOCS/`, and `scripts/`
directories (and this file) may be added to. The following source files are
**read-only to autonomous edits** — any modification requires explicit human
approval because it can affect Hermes self-healing ability:

- `hermes_routing/adapter.py`        ← the ONLY Hermes integration seam (host contract)
- `hermes_routing/plugin.py`         ← RouterPlugin entry point (hermes.plugins)
- `hermes_routing/router.py`         ← routing engine, `decide()` sync oracle, `SyncBudget`
- `hermes_routing/models.py`         ← all dataclasses + `model_dump()` serialization
- `hermes_routing/circuit_breaker.py`← `CircuitBreaker` + `SyncCircuitBreaker` async escape
- `hermes_routing/contract.py`       ← frozen public contract (header says DO NOT MODIFY)
- `hermes_routing/provider_gateway.py`← only module that performs HTTP; error taxonomy
- `hermes_routing/config.py`         ← router.yaml loader (env expansion, hot reload)
- `hermes_routing/classifier.py`     ← intention classification rules
- `hermes_routing/telemetry.py`      ← telemetry store
- `hermes_routing/__init__.py`       ← public exports / entry-point surface
- `pyproject.toml`                   ← entry-points, build, lint gates (HIGH RISK)
- `router.yaml.example`              ← shipped example config (HIGH RISK)

Automated edits to the above are FORBIDDEN unless:
1. The change preserves every invariant in section B, AND
2. The pre-change safety gate (`scripts/safety_gate.sh`) is green, AND
3. The new regression suite (`tests/test_immunity.py`) still passes.

---

## B) Critical invariants (enforced + tested)

Each invariant has a regression test in `tests/test_immunity.py` and/or a static
check in `scripts/audit_invariants.py`. Line references are against the frozen
source at v1.0.0.

| # | Invariant | Anchor (file:line) | Test / audit |
|---|-----------|--------------------|--------------|
| 1 | `adapter.py` is the Hermes integration seam. | `adapter.py:1-21,354` | `test_entry_points_present` |
| 2 | `hermes_agent.plugins -> adapter.register(ctx)` is the real host contract. | `pyproject.toml:49`; `adapter.py:354` | `test_entry_points_present` |
| 3 | Never inject `base_url` or `api_key` into OpenAI request kwargs. | `adapter.py:187-195`; `provider_gateway.py:181` | `test_adapter_never_injects_secrets`, `test_gateway_payload_has_no_secrets` |
| 4 | `_routed_by_plugin` metadata must never escape. | `adapter.py:146` (set) → `adapter.py:209` (pop); absent from `models.py` | `test_middleware_no_metadata_leak` |
| 5 | Streaming requests bypass routing unchanged. | `adapter.py:133-142` | `test_streaming_bypass_unchanged` |
| 6 | Auto-model requests (`*auto*` in model) bypass routing unchanged. | `adapter.py:134-142` | `test_auto_model_bypass_unchanged` |
| 7 | `model_dump()` always returns JSON-serializable dicts. | `models.py:292-313,330-332,345-347,360-362` | `test_model_dump_json_serializable` |
| 8 | `StreamChoice` preserves `message` and `delta` compatibility. | `models.py:323-332` | `test_streamchoice_preserves_message_and_delta` |
| 9 | Circuit-breaker async escape must not raise "event loop already running". | `circuit_breaker.py:288-324`; `router.py:209-240` | `test_sync_cb_runs_inside_running_loop` |
| 10 | Fail-open handling must never be simplified into silent failures. | `adapter.py:171-172,183-185,320-335,338-349`; `router.route()` raises | `test_middleware_fail_open_passthrough`, `test_feedback_hooks_never_raise` |
| 11 | `contract.py` is frozen; changes require a version bump. | `contract.py:3` | `audit_invariants.py` (header guard) |
| 12 | `Router.decide()` is the sync oracle used by the adapter, NOT `route()`. | `router.py:902-953`; memory seam note | `test_decide_is_sync_oracle` |
| 13 | Provider error taxonomy is preserved (500/429/timeout/conn/malformed). | `provider_gateway.py:143-263` | `test_http_500`, `test_http_429`, `test_timeout`, `test_connection_failure`, `test_malformed_json` |

**Failure-boundary regressions (priority list from the freeze order):**

- malformed JSON provider response → `test_malformed_json`
- HTTP 500 → `test_http_500`
- HTTP 429 → `test_http_429`
- timeout → `test_timeout`
- connection failure → `test_connection_failure`
- middleware failure passthrough → `test_middleware_fail_open_passthrough`
- streaming bypass → `test_streaming_bypass_unchanged`
- no secret leakage → `test_adapter_never_injects_secrets`, `test_gateway_payload_has_no_secrets`, `test_model_dump_no_secrets`
- no metadata leakage → `test_middleware_no_metadata_leak`

---

## Configuration & serialization are HIGH RISK

Any automated edit that touches the following must use **parser-aware
modification**, never blind text replacement:

- **JSON** — provider responses, `usage` payloads, `model_dump()` output.
- **YAML** — `router.yaml`, `router.yaml.example`, any config blob.
- **Python string literals** — router paths, model names, regex patterns.
- **regex** — `config.py:_ENV_RE`, `classifier.py:CLASSIFICATION_RULES`.
- **shell commands** — anything in `scripts/`.

Use `yaml.safe_load` / `yaml.safe_dump`, `json.loads` / `json.dumps`, `tomllib`,
and `ast` / `lib2to3` / `tokenize` for any programmatic edit. Never `sed`/`str.replace`
across these formats. The static audit (`audit_invariants.py`) parses
`pyproject.toml` with `tomllib` (parser-aware) rather than regex.

---

## Pre-change safety gate (run BEFORE any self-improvement change)

See `scripts/safety_gate.sh`. It enforces, in order:

1. `git status` clean (no uncommitted edits)
2. create a rollback point (`git tag prechange-<ts>`)
3. compile check (`python -m py_compile`)
4. import check (`python -c "import hermes_routing"`)
5. `pytest` (full suite, network tests deselected)
6. wheel build (`python -m build --wheel`)
7. wheel install test (into a throwaway venv, `--no-deps`)
8. entry-point verification (`hermes.plugins` + `hermes_agent.plugins`)

If any step fails, the gate aborts with a non-zero exit and the change is
blocked. Failure boundaries are covered by `tests/test_immunity.py`.

---

## STOP / ESCALATE

If a proposed change could affect Hermes self-healing ability — i.e. it touches
the adapter seam, the circuit-breaker async escape, the fail-open paths, or the
entry points — STOP and request human approval before proceeding. Do not
"improve" these paths speculatively.

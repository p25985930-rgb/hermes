#!/usr/bin/env python3
"""Parser-aware invariant audit for hermes_routing (PRODUCTION FREEZE).

This is a STATIC audit. It reads the frozen source with real parsers
(`ast`, `tomllib`) — never blind text replacement — and asserts the critical
invariants from DOCS/DO_NOT_BREAK.md hold. It exits non-zero if any invariant
is violated so it can gate CI / pre-change checks.

It does NOT modify any source file.
"""
from __future__ import annotations

import ast
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The package maps to the repo root itself (package-dir = {"hermes_routing": "."}).
PKG = ROOT if (ROOT / "adapter.py").exists() else ROOT / "hermes_routing"
PYPROJECT = ROOT / "pyproject.toml"

failures: list[str] = []


def _load_module(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


# ── Invariant checks ─────────────────────────────────────────────────────────


def check_contract_frozen() -> None:
    text = (PKG / "contract.py").read_text(encoding="utf-8")
    if "DO NOT MODIFY" not in text:
        failures.append("contract.py header guard 'DO NOT MODIFY' missing")


def check_entry_points() -> None:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    eps = data["project"]["entry-points"]
    if eps["hermes.plugins"].get("routing") != "hermes_routing.plugin:HermesRoutingPlugin":
        failures.append("entry-point hermes.plugins.routing is wrong")
    if eps["hermes_agent.plugins"].get("hermes_routing") != "hermes_routing.adapter":
        failures.append("entry-point hermes_agent.plugins.hermes_routing is wrong")


def check_adapter_seam() -> None:
    tree = _load_module(PKG / "adapter.py")
    # register(ctx) must exist (the host contract).
    has_register = any(
        isinstance(n, ast.FunctionDef) and n.name == "register"
        for n in tree.body
    )
    if not has_register:
        failures.append("adapter.register(ctx) missing")
    # Never inject base_url / api_key into the request kwargs.
    text = ast.unparse(tree)
    # Normalize quotes so we don't depend on ast.unparse's single-quote choice.
    text = text.replace('"', "'")
    # The rewrite must only set 'model' (and the transient marker), never base_url/api_key.
    if "request['base_url']" in text:
        failures.append("adapter injects base_url into request kwargs")
    if "request['api_key']" in text:
        failures.append("adapter injects api_key into request kwargs")
    # The marker must be popped before returning (no leak).
    if "request.pop('_routed_by_plugin'" not in text:
        failures.append("adapter does not pop _routed_by_plugin before returning")
    # Streaming / auto-model bypass must return the request unchanged.
    if "streaming or auto_model" not in text:
        failures.append("adapter missing streaming/auto-model bypass")


def check_models_serialization() -> None:
    tree = _load_module(PKG / "models.py")
    text = ast.unparse(tree)
    # Each model_dump must route through dataclasses.asdict / json-safe dump.
    for cls in ("ChatCompletionRequest", "StreamChoice", "ChatCompletionResponse", "TokenUsage"):
        # crude presence: class defined and has model_dump returning asdict
        if f"class {cls}" not in text:
            failures.append(f"models.py missing class {cls}")
    if "dataclasses.asdict" not in text:
        failures.append("models.model_dump does not use dataclasses.asdict (JSON-safety)")


def check_circuit_breaker_async_escape() -> None:
    tree = _load_module(PKG / "circuit_breaker.py")
    text = ast.unparse(tree)
    # The worker-thread escape path must be present (avoids 'event loop already running').
    if "ThreadPoolExecutor" not in text:
        failures.append("SyncCircuitBreaker missing worker-thread escape (event loop already running risk)")
    if "asyncio.new_event_loop()" not in text:
        failures.append("SyncCircuitBreaker missing per-thread event loop")


def check_fail_open() -> None:
    tree = _load_module(PKG / "adapter.py")
    text = ast.unparse(tree)
    # Fail-open: routing/feedback must not let exceptions escape the request path.
    if "Routing decision failed" not in text:
        failures.append("adapter missing fail-open log for routing decision")
    if "return None" not in text:
        failures.append("adapter missing fail-open passthrough (return None)")


def main() -> int:
    print(f"Auditing hermes_routing invariants (parser-aware) at: {ROOT}")
    check_contract_frozen()
    check_entry_points()
    check_adapter_seam()
    check_models_serialization()
    check_circuit_breaker_async_escape()
    check_fail_open()

    if failures:
        print("\nINVARIANT VIOLATIONS:")
        for f in failures:
            print(f"  - {f}")
        print(f"\n{len(failures)} violation(s) detected. Stop.")
        return 1
    print("\nAll static invariants OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

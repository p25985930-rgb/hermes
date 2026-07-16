"""v1.2 configuration-consistency tests (Option B).

These exercise the Hermes core model-resolution shim
``hermes_cli.config._resolve_model_consistency``. They are guarded so they SKIP
(rather than fail) in environments where ``hermes_cli`` is not importable, so
they never break the isolated plugin test run.

Scope: inheritance of empty subsystem model keys from the canonical
``model.default``; explicit values never overwritten; compression default
resolution; configurable compression timeout.
"""
import os
import sys

import pytest

# Locate the installed hermes_cli package (Hermes venv). The routing plugin
# tests run under the same interpreter, so this import is expected to succeed
# in the deployment venv; in a bare plugin-only environment it will skip.
try:
    from hermes_cli.config import _resolve_model_consistency  # type: ignore
    _HAVE_CORE = True
except Exception:  # pragma: no cover - environment dependent
    _HAVE_CORE = False


pytestmark = pytest.mark.skipif(
    not _HAVE_CORE, reason="hermes_cli not importable in this environment"
)


def _base_config(model_default="oc/deepseek-v4-flash-free", provider="custom"):
    return {
        "model": {"default": model_default, "provider": provider},
        "delegation": {"model": ""},
        "chat": {},
        "agent": {},
        "auxiliary": {"compression": {"model": "", "provider": "auto"}},
        "compression": {},
    }


def test_empty_subsystem_keys_inherit_canonical():
    cfg = _base_config()
    out = _resolve_model_consistency(cfg)
    assert out["worker_model"] == "oc/deepseek-v4-flash-free"
    assert out["delegation"]["model"] == "oc/deepseek-v4-flash-free"
    assert out["chat"]["model"] == "oc/deepseek-v4-flash-free"
    assert out["agent"]["model"] == "oc/deepseek-v4-flash-free"
    assert out["auxiliary"]["compression"]["model"] == "oc/deepseek-v4-flash-free"


def test_explicit_subsystem_key_not_overwritten():
    cfg = _base_config()
    cfg["delegation"]["model"] = "auto/best-coding"
    cfg["worker_model"] = "llama-3.3-70b-versatile"
    out = _resolve_model_consistency(cfg)
    # Explicit values preserved exactly.
    assert out["delegation"]["model"] == "auto/best-coding"
    assert out["worker_model"] == "llama-3.3-70b-versatile"
    # Non-explicit ones still inherit canonical.
    assert out["chat"]["model"] == "oc/deepseek-v4-flash-free"
    assert out["agent"]["model"] == "oc/deepseek-v4-flash-free"


def test_compression_default_model_used_when_configured():
    cfg = _base_config()
    cfg["compression"]["default_model"] = "groq/llama-3.1-8b-instant"
    cfg["auxiliary"]["compression"]["model"] = ""
    out = _resolve_model_consistency(cfg)
    assert out["auxiliary"]["compression"]["model"] == "groq/llama-3.1-8b-instant"


def test_compression_timeout_defaulted_when_absent():
    cfg = _base_config()
    cfg["auxiliary"]["compression"].pop("timeout", None)
    out = _resolve_model_consistency(cfg)
    assert out["auxiliary"]["compression"]["timeout"] == 120


def test_explicit_compression_timeout_preserved():
    cfg = _base_config()
    cfg["auxiliary"]["compression"]["timeout"] = 180
    out = _resolve_model_consistency(cfg)
    assert out["auxiliary"]["compression"]["timeout"] == 180


def test_no_canonical_model_leaves_keys_empty_safe():
    cfg = _base_config(model_default="")
    out = _resolve_model_consistency(cfg)
    # With no canonical model, empty keys stay empty (no crash, no fake value).
    # The deployed hermes_cli contract may omit worker_model entirely when the
    # canonical model is empty, so guard with .get() (version-skew safe).
    assert out.get("worker_model", "") == ""
    assert out["delegation"]["model"] == ""
    # Compression falls back to the (empty) compression default -> still empty.
    assert out["auxiliary"]["compression"]["model"] == ""

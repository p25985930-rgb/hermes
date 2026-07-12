"""Tests for the dynamic package locator used by scripts/safety_gate.sh.

Covers the three documented layouts:
  * repo layout        (flat: modules at repo root)
  * clean clone layout (flat checkout; must ignore a stray nested package dir)
  * wheel layout       (modules under hermes_routing/)
plus the not-found error path.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCATOR = REPO_ROOT / "scripts" / "_locate_pkg.py"


def _run(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(LOCATOR), str(root)],
        capture_output=True,
        text=True,
    )


def _write_flat(root: Path) -> None:
    for m in ("adapter.py", "router.py", "models.py"):
        (root / m).write_text(f"# {m}\n")


def test_repo_layout(tmp_path: Path) -> None:
    _write_flat(tmp_path)
    res = _run(tmp_path)
    assert res.returncode == 0, res.stderr
    assert Path(res.stdout.strip()) == tmp_path


def test_clean_clone_layout_ignores_nested_pkgdir(tmp_path: Path) -> None:
    # A flat checkout that also contains a stray nested package dir
    # (e.g. left over from a previous `python -m build`).
    _write_flat(tmp_path)
    nested = tmp_path / "build" / "lib" / "hermes_routing"
    nested.mkdir(parents=True)
    (nested / "adapter.py").write_text("# nested\n")
    res = _run(tmp_path)
    assert res.returncode == 0, res.stderr
    # Must resolve to the flat repo root, NOT the nested dir.
    assert Path(res.stdout.strip()) == tmp_path


def test_wheel_layout(tmp_path: Path) -> None:
    pkg = tmp_path / "hermes_routing"
    pkg.mkdir()
    for m in ("adapter.py", "router.py", "models.py"):
        (pkg / m).write_text(f"# {m}\n")
    res = _run(tmp_path)
    assert res.returncode == 0, res.stderr
    assert Path(res.stdout.strip()) == pkg


def test_not_found_errors(tmp_path: Path) -> None:
    res = _run(tmp_path)
    assert res.returncode == 1
    assert "could not locate" in res.stderr.lower()

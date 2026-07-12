#!/usr/bin/env python3
"""
Dynamic locator for the hermes_routing package source tree.

The safety gate previously hard-coded `hermes_routing/*.py`, which assumes a
nested package directory. Reality: the repository is FLAT (pyproject maps
`hermes_routing` -> `.`), so the modules live at the repo root. This helper
resolves the package directory for any of the supported layouts:

  * repo / dev layout     -> modules at repo root (flat):  <root>/adapter.py
  * clean clone layout    -> same flat layout after a fresh `git clone`
  * wheel / installed src -> modules under package dir:    <root>/hermes_routing/adapter.py

It prints the resolved absolute package directory and exits 0. If neither
layout is found it prints an error to stderr and exits 1 (so the gate can die
with a clear message instead of a cryptic `py_compile` glob failure).

This intentionally mirrors the resolution logic already used by
scripts/audit_invariants.py (PKG = ROOT if adapter.py else ROOT/hermes_routing).
"""
from __future__ import annotations

import sys
from pathlib import Path

# Marker modules whose presence identifies the package root.
CORE_MODULES = ("adapter.py", "router.py")


def locate(root: Path) -> Path | None:
    """Return the package directory under ``root`` or None if not found."""
    root = Path(root).resolve()
    # Flat repo / dev checkout (also what a clean `git clone` yields).
    if all((root / m).is_file() for m in CORE_MODULES):
        return root
    # Wheel-extracted / installed source tree: package dir present.
    pkg = root / "hermes_routing"
    if pkg.is_dir() and all((pkg / m).is_file() for m in CORE_MODULES):
        return pkg
    return None


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    found = locate(root)
    if found is None:
        print(f"ERROR: could not locate hermes_routing package under {root}", file=sys.stderr)
        return 1
    print(str(found))
    return 0


if __name__ == "__main__":
    sys.exit(main())

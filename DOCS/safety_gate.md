# Safety Gate Hardening (Phase 1.5)

## Scope
Make `scripts/safety_gate.sh` locate the package dynamically instead of the
hard-coded `hermes_routing/*.py` glob that assumed a nested package directory.

## Fixes applied

### 1. Dynamic package locator (the stated task)
`Step 3` previously ran `python -m py_compile hermes_routing/*.py`. The repo is
**flat** (`pyproject.toml` sets `package-dir = {"hermes_routing" = "."}`), so the
modules live at the repo root and the glob matched nothing → false abort.

Now a small helper `scripts/_locate_pkg.py` resolves the package dir for every
supported layout, and the gate consumes its output:

    PKG_DIR="$(python scripts/_locate_pkg.py "$REPO_NATIVE")" || die ...
    python -m py_compile "$PKG_DIR"/*.py

The locator's precedence:
  1. flat repo / dev checkout — `adapter.py` + `router.py` at repo root;
  2. clean clone — same flat layout (ignores a stray `build/lib/hermes_routing/`);
  3. wheel / installed source — modules under `hermes_routing/`.

If none match it exits 1 with a clear error so the gate fails loudly and
correctly.

### 2. MSYS path translation (adjacent, pre-existing)
The native Windows `python` could not resolve the MSYS-derived `$REPO`
(`/c/Users/...` was mangled to `\c\Users\...`). Added `REPO_NATIVE` via
`cygpath -w` for native-Python argv, while shell ops keep the POSIX `$REPO`.

### 3. Throwaway venv deps (adjacent, pre-existing)
Step 7/8 installed the wheel with `--no-deps`, but `hermes_routing` imports
`httpx`/`pyyaml`/`pydantic` at load time (declared runtime deps), so the import
and entry-point checks failed. Changed to a plain `pip install <wheel>` so the
declared runtime deps are pulled into the throwaway venv and the wheel is
actually exercised. (Network access to PyPI is available on this host.)

## Tests
`tests/test_locate_pkg.py` covers: repo layout, clean-clone precedence, wheel
layout, and the not-found error path (4 tests).

## Verification
`safety_gate.sh` now passes all 8 steps end-to-end on this host; full `pytest`
suite (65 passed) and `audit_invariants.py` (all static invariants OK) remain
green.

## Note
Step 4 (import check) still relies on a pre-installed wheel (`import
hermes_routing`) — that is the gate's existing design (steps 6–7 build and
install the wheel) and is unchanged.

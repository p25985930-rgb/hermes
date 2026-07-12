#!/usr/bin/env bash
# Pre-change safety gate for hermes_routing (PRODUCTION FREEZE / IMMUNITY HARDENING).
#
# Run this BEFORE any autonomous self-improvement change. It enforces:
#   1. git status clean
#   2. create rollback point (git tag)
#   3. compile check
#   4. import check
#   5. pytest (network tests deselected)
#   6. wheel build
#   7. wheel install test (throwaway venv, --no-deps)
#   8. entry-point verification
#
# Any failure aborts the gate with a non-zero exit. No source is modified by
# this script; it only creates a tag and a temp venv.
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1

# Native Windows path used when passing the repo root to NATIVE (non-MSYS)
# Python executables. MSYS auto-translates POSIX args to Windows paths but can
# mangle drive-relative forms (e.g. /c/Users -> \c\Users); feeding an explicit
# C:\... path avoids that. Shell-level operations keep using $REPO (POSIX).
if command -v cygpath >/dev/null 2>&1; then
  REPO_NATIVE="$(cygpath -w "$REPO")"
else
  REPO_NATIVE="$REPO"
fi

log() { printf '[safety-gate] %s\n' "$*"; }
die() { printf '[safety-gate] FAILED: %s\n' "$*" >&2; exit 1; }

# 1. git status clean (allow untracked output files like build/, dist/, .egg-info, *.db)
log "Step 1/8: git status clean check"
if ! git diff --quiet || ! git diff --cached --quiet; then
  die "working tree has staged/unstaged changes. Commit or stash first."
fi
# Warn (but do not fail) on stray untracked files; ignore build artifacts.
untracked="$(git status --porcelain --untracked-files=all | grep '^??' | grep -vE 'build/|dist/|\.egg-info/|\.db$|__pycache__/|\.mypy_cache/|\.ruff_cache/|\.pytest_cache/' || true)"
if [ -n "$untracked" ]; then
  log "WARNING: untracked files present (will not block):"
  echo "$untracked" | sed 's/^/    /'
fi

# 2. rollback point
log "Step 2/8: create rollback point"
TS="$(date +%Y%m%d-%H%M%S)"
TAG="prechange-${TS}"
git tag -f "$TAG" >/dev/null 2>&1 || die "could not create tag $TAG"
log "created rollback tag: $TAG"

# 3. compile check — locate package dynamically (flat repo vs wheel layout)
log "Step 3/8: compile check"
PKG_DIR="$(python scripts/_locate_pkg.py "$REPO_NATIVE")" \
  || die "could not locate hermes_routing package under $REPO"
log "located package at: $PKG_DIR"
python -m py_compile "$PKG_DIR"/*.py || die "py_compile failed"

# 4. import check
log "Step 4/8: import check"
python -c "import hermes_routing; import hermes_routing.adapter; import hermes_routing.plugin" \
  || die "import check failed"

# 5. pytest (exclude network tests)
log "Step 5/8: pytest (network deselected)"
python -m pytest -q -m "not network" || die "pytest failed"

# 6. wheel build
log "Step 6/8: wheel build"
rm -rf dist build
python -m build --wheel || die "wheel build failed"

WHEEL="$(ls -1 dist/*.whl | head -n1)"
[ -n "$WHEEL" ] || die "no wheel produced"
log "built $WHEEL"

# 7. wheel install test (throwaway venv, --no-deps)
log "Step 7/8: wheel install test"
# Create the venv under a NATIVE temp dir so the Scripts/python path resolves
# under the native (non-MSYS) python. mktemp -d yields an MSYS /tmp path that
# the shell cannot use to reach <venv>/Scripts/python for native Python.
VENV_NATIVE="$(python -c 'import tempfile,sys; sys.stdout.write(tempfile.mkdtemp())')/venv"
python -m venv "$VENV_NATIVE" || die "venv creation failed"
VENV_PY="$VENV_NATIVE/Scripts/python"
"$VENV_PY" -m pip install --quiet "$(cygpath -w "$WHEEL")" \
  || die "wheel install failed"
"$VENV_PY" -c "import hermes_routing; print('wheel import OK', hermes_routing.__version__)" \
  || die "wheel import check failed"

# 8. entry-point verification
log "Step 8/8: entry-point verification"
"$VENV_PY" - <<'PY' || die "entry-point verification failed"
import importlib.metadata as md
eps = md.entry_points(group="hermes.plugins")
assert any(ep.name == "routing" and ep.value == "hermes_routing.plugin:HermesRoutingPlugin" for ep in eps), "hermes.plugins wrong"
eps2 = md.entry_points(group="hermes_agent.plugins")
assert any(ep.name == "hermes_routing" and ep.value == "hermes_routing.adapter" for ep in eps2), "hermes_agent.plugins wrong"
# Actually load the targets.
plugin_ep = next(ep for ep in eps if ep.name == "routing")
plugin_ep.load()
adapter_ep = next(ep for ep in eps2 if ep.name == "hermes_routing")
adapter_mod = adapter_ep.load()
assert hasattr(adapter_mod, "register"), "adapter has no register()"
print("entry points OK")
PY

# cleanup venv
rm -rf "$VENV_NATIVE"

log "SAFETY GATE PASSED. Rollback tag: $TAG"

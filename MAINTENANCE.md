# Hermes Routing — Maintenance Workflow (Frozen Baseline)

This document defines the **only** approved workflow for changing the Hermes
Routing runtime. It supersedes any ad-hoc "improvement" impulse. The runtime is
frozen by default; changes happen only to fix *reproduced* defects.

Every future runtime change MUST follow this pipeline, in order. Each gate is a
hard stop: do not proceed to the next step until the current one is satisfied.

```
Reproduce
   ↓
Failing regression test
   ↓
Human approval
   ↓
CHANGE IMPACT
   ↓
Implement (authorized scope only)
   ↓
Safety gate (scripts/safety_gate.sh)
   ↓
Immunity suite (tests/test_immunity.py)
   ↓
Adversarial suite (tests/test_concurrency_attribution.py,
                   tests/test_phase3_1_hardening.py, etc.)
   ↓
Wheel verification (build → uninstall → install --no-deps → entry-point check)
   ↓
Release report (PASS/FAIL, files changed, tests run, rollback status)
```

### Step 1 — Reproduce
Identify a concrete, observed defect. A defect is real only if it can be
reproduced deterministically (a failing harness, a log, a live signal).
**No change starts from a hypothesis or a style opinion.**

### Step 2 — Failing regression test
Write a test that fails against the *current* code and captures the defect
precisely. The test is the contract for "fixed". Do not modify source until
this test exists and is red.

### Step 3 — Human approval
Present the reproduction + failing test to a human. **Runtime files may not be
modified without explicit human sign-off.** This is non-negotiable. Autonomous
edits to frozen files (see BASELINE.md) are forbidden unless all three
conditions in DO_NOT_BREAK.md hold AND a human approved.

### Step 4 — CHANGE IMPACT
Emit a CHANGE IMPACT block: which files change, which frozen invariants are
preserved, out-of-scope items discovered, and the rollback anchor (a
`prechange-<ts>` git tag over a `git stash create`). State the expected
behavioural delta explicitly.

### Step 5 — Implement
Edit **only** the authorized frozen files needed for the fix, and only within
the minimal scope that closes the defect. Do not refactor, optimize, or
"clean up" adjacent code. Preserve every invariant in RUNTIME_INVARIANTS.md.

### Step 6 — Safety gate
Run `scripts/safety_gate.sh` (or its individual steps): clean-tree assertion
(waived only when a rollback anchor already exists for the in-flight change),
rollback tag, compile, import, full `pytest -m "not network"`, wheel build,
wheel install test, entry-point verification. Any non-zero exit blocks the
change.

### Step 7 — Immunity suite
`pytest tests/test_immunity.py` must pass. These tests pin the frozen-source
failure boundaries (malformed JSON, 500, 429, timeout, connection failure,
middleware passthrough, streaming bypass, no secret/metadata leak). A failure
means a self-healing invariant regressed.

### Step 8 — Adversarial suite
Run the concurrency / attribution / stress tests
(`tests/test_concurrency_attribution.py`, `tests/test_phase3_1_hardening.py`,
and any future adversarial harness). These prove the fix holds under
interleaving and sustained load, and that no new leak/race was introduced.

### Step 9 — Wheel verification
`python -m build --wheel` → `pip uninstall -y hermes-routing` →
`pip install --no-deps dist/*.whl` → verify entry points from the **installed**
package. The deployed artifact, not the source tree, is what ships.

### Step 10 — Release report
Report: PASS/FAIL, files changed, tests run (with counts), rollback status, and
any remaining known risks. Update RELEASE_NOTES.md / BASELINE.md only as
documentation (never as a substitute for a gate).

---

## What is forbidden under this workflow

- Speculative improvements ("this could be cleaner").
- AI-driven "cleanup" passes over frozen files.
- Refactoring without a measured, defect-driven benefit.
- Changing behaviour to match a preference rather than a reproduced defect.
- Modifying frozen files without steps 1–3 (reproduce + failing test + human
  approval) completed.
- Skipping the safety gate, immunity suite, or wheel verification.

## When to STOP and escalate

If a proposed change touches the adapter seam, the circuit-breaker async
escape, the fail-open paths, or the entry points — and is not a reproduced
defect with human approval — STOP and request human review. Do not "improve"
these paths speculatively (per DO_NOT_BREAK.md §STOP/ESCALATE).

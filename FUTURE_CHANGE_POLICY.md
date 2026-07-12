# Hermes Routing — Future Change Policy

This policy is the standing rule for the v1.0.0 production baseline. It is
deliberately restrictive. The runtime is correct and verified; the cost of an
untested "improvement" to the Hermes integration seam is higher than the value
of the improvement.

## 1. Runtime is frozen by default

The runtime (all files listed as frozen in BASELINE.md) is read-only unless a
change passes the full MAINTENANCE.md pipeline. "Frozen" means: no autonomous
edit without the explicit preconditions in DO_NOT_BREAK.md AND human approval.

## 2. Runtime changes require a reproduced defect

A change to a runtime file may begin **only** when a concrete defect has been
reproduced deterministically (a failing harness, a log, a live signal). A
defect is not a feeling, a style preference, or a hypothetical risk. If it
cannot be reproduced, it is not a change trigger.

## 3. No speculative improvements

Do not change runtime code "because it could be better", "for clarity", "to use
a newer API", or "to reduce complexity". Those are not defects. They are out of
scope while the baseline is in force.

## 4. No AI "cleanup"

Autonomous cleanup passes — reformatting, renaming, reordering, deduplicating,
or "tidying" frozen files — are forbidden. An LLM-driven cleanup of the adapter
seam is exactly the failure mode this freeze exists to prevent: it can silently
break the Hermes integration contract while appearing benign.

## 5. No refactoring without measurable benefit

Refactoring is permitted **only** when it is the minimal, necessary part of
fixing a reproduced defect, and the measurable benefit is the defect closure
itself (e.g. the Phase 3.1 change was a fix, not a refactor). Standalone
refactors with no reproduced defect and no measurable behaviour/perf/safety gain
are not allowed.

## 6. Tests are evidence

A change is "done" only when:
- a failing regression test existed before the fix (proof the defect was real),
- that test passes after the fix,
- the immunity suite (`tests/test_immunity.py`) still passes (no frozen
  invariant regressed),
- the adversarial/concurrency suites still pass,
- `scripts/audit_invariants.py` is green,
- the full `pytest -m "not network"` suite is green,
- the wheel builds, installs (`--no-deps`), and its entry points verify.

Tests are the contract. A change without passing tests is not a change — it is
an unverified edit.

## 7. Human approval required before modifying runtime files

No frozen file (BASELINE.md list) may be edited without explicit human sign-off
on the reproduction + failing test + CHANGE IMPACT block. This is the single
hardest gate. Autonomous edits to frozen files are forbidden except under the
three conditions in DO_NOT_BREAK.md, which themselves presuppose a reproduced
defect and a green safety gate.

## 8. Authorized scope

Only `tests/`, `DOCS/`, and `scripts/` may be freely added to (new regression
tests, reports, tooling). Runtime behaviour changes stay in the minimal set of
frozen files needed for the fix, and must preserve every invariant in
RUNTIME_INVARIANTS.md.

## 9. Escalation

If a proposed or in-progress change could affect Hermes self-healing — the
adapter seam, the circuit-breaker async escape, the fail-open paths, or the
entry points — and is not a reproduced defect with human approval, STOP and
request human review (DO_NOT_BREAK.md §STOP/ESCALATE). Do not proceed.

## 10. Rollback is always available

Every controlled change creates a `prechange-<ts>` git tag over a
`git stash create` of the pre-change tree. If a change is wrong, restore via
`git stash apply <stash-sha>` or reset to the tag. The baseline is recoverable.

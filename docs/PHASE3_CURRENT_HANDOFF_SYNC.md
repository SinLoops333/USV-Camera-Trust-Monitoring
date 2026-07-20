# Phase 3 — current handoff sync (read first)

**Purpose:** One short entry point for the next agent. Details live in the linked files; this file does not duplicate the inventory.

## Project-control (volatile + handoff)

1. [`PROJECT_STATE.md`](../PROJECT_STATE.md) — active stack, canonical runs, do-not-touch list, immediate next step.
2. [`AGENT_HANDOFF.md`](../AGENT_HANDOFF.md) — scope, settled decisions, evidence conclusions, what not to do.

## Evidence for v3 label spec (draft next)

3. [`docs/PROXY_LABEL_RECALIBRATION_STUDY.md`](PROXY_LABEL_RECALIBRATION_STUDY.md) — v2 semantics vs human review; graded direction; sequencing.
4. [`docs/CROSS_MODAL_CONSISTENCY_LITERATURE_AND_AUDIT_PLAN.md`](CROSS_MODAL_CONSISTENCY_LITERATURE_AND_AUDIT_PLAN.md) — literature + pointers to audit and crosswalk.
5. [`test/run_characterize_sixbag_active_20260419/v2_human_cross_modal_crosswalk/V2_HUMAN_CROSS_MODAL_CROSSWALK_FINDINGS.md`](../test/run_characterize_sixbag_active_20260419/v2_human_cross_modal_crosswalk/V2_HUMAN_CROSS_MODAL_CROSSWALK_FINDINGS.md) — human vs v2 vs cross-modal; **read `nearest_manifest_distance` caveat**.

## Next technical task (spec only)

Draft **`configs/label_spec_reliability_v3.yaml`** as a **specification only** — no v3 JSONL generation, no training, no τ or cleanup change until the spec is reviewed and approved.

**Last updated:** 2026-04-19.

# Project instructions for Cursor agents

This workspace is the **USV camera reliability / trust** project, running on ROS Noetic inside the `4WD_description` package. It is organized in two layers:

- **Phase 3 restart** — `camera_phase3_restart/` — the **active architecture**. All current engineering, training, and evaluation happens here.
- **Phase 2 legacy** — `~/catkin_ws/src/4WD_description/src/camera/` (everything outside `camera_phase3_restart/`) — **reference only**. Do not treat as active. Do not overwrite.

## Read first

0. Optional one-screen pointer: `docs/PHASE3_CURRENT_HANDOFF_SYNC.md` — links to the files below without duplicating inventory.
1. `PROJECT_STATE.md` — current volatile facts (active checkpoint, threshold, cleanup knobs, canonical reference runs).
2. `AGENT_HANDOFF.md` — what is settled, what is in progress, what not to reopen.
3. `PROJECT_INVENTORY_AND_STATE.md` — authoritative inventory and long-form project context.
4. `roadmap.md` — ordered next actions.

After any **technical** change (code, configs, eval runs, new artifacts, conclusions), update the relevant **project-control** files (`PROJECT_STATE.md`, `AGENT_HANDOFF.md`, `roadmap.md`, and surgically `PROJECT_INVENTORY_AND_STATE.md` when structure or canonical paths change) per `.cursor/rules/context-maintenance.mdc`.

**v3 label work:** the next engineering step is **`configs/label_spec_reliability_v3.yaml` as SPEC ONLY** (grounded in `docs/PROXY_LABEL_RECALIBRATION_STUDY.md`, cross-modal audit, and `v2_human_cross_modal_crosswalk/`). Do **not** generate v3 JSONL, retrain, or change τ or cleanup as a substitute until that spec is written and approved.

For any change that touches models, configs, thresholds, cleanup, bag scope, or eval protocol, also check:
- `docs/ARCHITECTURE_SPEC.md`, `docs/PHASE_5_PLAN.md`, `docs/ACTIVE_RELIABILITY_OPERATING_POINT.md`, `docs/EVAL_PROTOCOL.md`, `docs/PROPOSAL_CLEANUP.md`.

## Active system (default, do not change casually)

| Component | Value |
|---|---|
| Proposal branch | Grounding DINO (HF `IDEA-Research/grounding-dino-tiny`) |
| Context branch | Mask2Former (HF `facebook/mask2former-swin-tiny-ade-semantic`) |
| Paired stack config | `configs/paired_stack.yaml` |
| Proposal cleanup | **ON by default** (conservative same-class dedup inside the adapter) |
| Labels | Proxy **v2.0** on the DINO + Mask2Former manifest |
| Feature vector | Handcrafted **14-D** with 3 interaction terms |
| Checkpoint | `outputs/phase5_reliability/run_interactfeat_v20_20260416/checkpoint_best_pr_auc.pt` |
| Runtime threshold | **≈ 0.8823** (`max_min_precision_recall`) — **not 0.5**, **not min-BCE** |
| Packaged operating point | `configs/active_reliability_operating_point.json` |
| Runtime entry | `runtime/packaged_reliability_entry.py` (no silent fallback) |

## Current workflow

- **Bag-driven evaluation** is the current working mode. Two scripts, two protocols (see `docs/EVAL_PROTOCOL.md`):
  - Focused single-bag studies → `scripts/run_phase3_bag_eval.sh` (default **characterize / 1.0 Hz**).
  - Comparable multi-bag evidence bundles → `scripts/run_phase3_benchmark_bundle.sh` (**light / 0.2 Hz**).
- Canonical six-bag corpus: `~/bags/usv/newbags_2021/{dusk_barge,dusk_mooring,dusk_party_glare,move_pass_launch,night_bridge,night_tanker}.bag`.
- Canonical characterize reference: `test/run_night_bridge_characterize_reference_20260417/`.

## Do NOT, unless explicitly asked

- Retrain the reliability head.
- Change the packaged runtime threshold.
- Change cleanup knobs in `configs/paired_stack.yaml` → `proposal_branch.grounding_dino.proposal_cleanup`.
- Swap the proposal or context branch (DINO / Mask2Former are the active decisions).
- Expand evaluation past the six `newbags_2021` bags.
- Modify or delete anything under `test/run_*/` (evidence bundles are immutable).
- Overwrite anything in Phase 2 (the legacy `camera/` tree outside `camera_phase3_restart/`).
- Silently fall back to `checkpoint_best.pt` (min-BCE) or `t=0.5`.
- Create a new "restart" folder. Active work stays inside `camera_phase3_restart/`.
- Confuse selected scored panels (post-scoring reliability view) with full DINO proposal overlays (raw detector field). See `docs/PROPOSAL_CLEANUP.md`.

## Scope discipline

- The project **emulates** the structure of Feng et al. 2020 (proposal branch + context branch + proposal-conditioned reliability + uncertainty hooks). It does **not** claim to reproduce that paper.
- Uncertainty is **MC dropout on the reliability head only**. Proposal-regression variance, class-logit variance, and full fusion posteriors are deferred hooks.
- Labels are **proxy**, not human truth.

## Style for agent output

- Prefer targeted edits over broad rewrites.
- Keep commits surgical. Do not reformat or rename files as a side effect.
- When uncertain about active values (threshold, checkpoint, knob), re-check `PROJECT_STATE.md` and `configs/active_reliability_operating_point.json` before acting.
- Mark anything uncertain as "needs verification" rather than inventing.

## Context maintenance rule

Every future task must treat project context as a first-class artifact:

- **Start** by reading `PROJECT_STATE.md` and `AGENT_HANDOFF.md` (then `roadmap.md` and task-relevant docs).
- **End** by updating the relevant context files whenever a *meaningful* project / code / config / eval change occurred. Meaningful includes: active stack, configs, checkpoint/threshold/operating point, proposal cleanup, eval protocol, bag-eval scripts, run folders, labels, training behavior, launch behavior, major conclusions, roadmap/next step, or artifact locations.
- If no context files were updated, the response must explicitly state so and explain why.

Full rule + update map: `.cursor/rules/context-maintenance.mdc`.
Required response tail (sections A–E: files changed, commands run, context files updated, context files not updated and why, new next step) is defined there.

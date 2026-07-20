# Branch and version guide

This repository keeps **distinct project versions on separate branches** so the paper narrative stays unambiguous.

## `main` (default)

- Full research workspace: `phase2/` + `phase3/` + `ros_launch/`.
- **Runtime truth for Phase 3:** proxy labels **v2.0**, PR-AUC checkpoint, τ ≈ 0.8823, proposal cleanup ON.
- v3 code and labels may be present for documentation, but v3 is **not** the active operating point.

## `phase2-heuristic-trust`

- Phase 2 only: heuristic / profile-based camera trust monitoring.
- Matches the early paper sections (`paper_sections/`: trust framework, alarms, profiles, multivariate diagnostic).
- Use this branch when citing or reproducing the **pre–learned-reliability** system.

## `phase3-v2-reliability`

- Phase 3 stack with **v2 as the declared active baseline**.
- Includes `VERSION.md` stating v2 defaults and that v3 must stay inactive.
- Prefer this branch for “current production-style” claims in the paper.

## `phase3-v3-graded-labels`

- Phase 3 stack with **v3 graded / soft labels** and the inactive v3 evaluation package.
- Status: **quarantined** — bag evidence shows systemic over-permissiveness (infrastructure/clutter accepted; watercraft under-scored).
- Use for paper discussion of label redesign and failure analysis — **not** for deployment.

## What is not versioned as a branch

- Individual bag runs live under `phase3/test/run_*` on the Phase 3 branches.
- Detector/context ablations (YOLO11, SegFormer, legacy_waterseg) are config variants inside Phase 3, not separate git branches.

## Author attribution

All commits are authored as **Mohamed Y Salem** (`83417785+SinLoops333@users.noreply.github.com`).
Tooling assistants are not listed as co-authors.

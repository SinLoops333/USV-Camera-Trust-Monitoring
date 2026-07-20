# ROS bag inventory — Phase 3 restart / Phase 5 data scope

**Date:** 2026-04-15 (course-correction update)  
**Purpose:** Record **all** bag collections found under the user’s storage that are relevant for planning. This is **not** a statement that every bag has been validated for `/center_camera/image_color/compressed` or for USV maritime content.

---

## 1. Canonical benchmark corpus (already validated)

| Location | Count | Role |
|----------|-------|------|
| `~/bags/usv/newbags_2021/*.bag` | **6** | **Primary Phase 3 benchmark** — inspected in `reference_notes/OLD_WORKSPACE_INSPECTION.md`; shared center compressed topic; drives the 240-frame paired scaffold today. |

Subfolder `~/bags/usv/newbags_2021/_excluded_no_center_cam/` (if present) is excluded by project convention.

---

## 2. Additional USV / maritime-style bags (same `usv` tree)

| Path | Notes (from filename only) |
|------|-----------------------------|
| `~/bags/usv/basin.bag` | Likely outdoor water / basin scene — **verify topics** before extraction. |
| `~/bags/usv/ferry.bag` | Ferry / vessel context — **verify**. |
| `~/bags/usv/sail.bag` | Sailing scene — **verify**. |
| `~/bags/usv/sunset_ride.bag` | Low-light / glare candidate — **verify**. |

**Phase 5 recommendation:** **do not** fold these into the default Phase 5 train split until the same topic/camera checks used for `newbags_2021` are run. Treat as **Phase 5+ expansion** or **generalization validation** once verified.

---

## 3. Large `new_bags` batch (robot / uniform naming)

| Location | Approx. count | Notes |
|----------|----------------|------|
| `~/bags/new_bags/out_uniform_batch/0good/*.bag` | many | Names suggest weather/stress proxies (`rain`, `fog`, `shake`, `spray`, etc.). **Not** verified for USV center camera topic. |
| `~/bags/new_bags/out_uniform_batch/0bad/*.bag` | several | Filename prefix `0bad` — candidate **degraded** tier for future nominal vs stressed work **after** topic validation. |
| `~/bags/new_bags/out_uniform_batch/0maybe/*.bag` | several | Uncertain quality tier. |

**Phase 5 recommendation:** **later training or validation only** after: (1) topic inspection, (2) alignment with project USV vs indoor/outdoor scope. Good candidate pool for **stressed-condition generalization**, not for the current six-bag scaffold.

---

## 4. Other `~/bags` collections (mostly non-USV)

| Location | Content (inferred) |
|----------|---------------------|
| `~/bags/good/*.bag` | Indoor / campus / calibration-style names (`bundle*`, `EERC`, `pitch502`, etc.). |
| `~/bags/{nav-004,triangle-001,circle-002,square-005,Lines-003}.bag` | Geometry / nav test bags. |
| `~/bags/good/` + loose files | Mixed experiments. |

**Phase 5 recommendation:** **out of scope** for the USV camera reboot unless a specific experiment requires them.

---

## 5. Bags outside `~/bags` (sporadic)

Examples found during search: `~/MH_01_easy.bag` (EuRoC-style), `~/floam.bag`, `~/pp_breath/src/scripts/sunken_city2.bag`, RealSense test bags, calibration trees under `Documents/`, Turtlebot slam bags. Treat as **unrelated** unless explicitly pulled into a future experiment.

---

## 6. Totals (approximate)

| Scope | Approx. `.bag` files |
|--------|----------------------|
| Under `~/bags/` only | **94** (includes benchmark + new_bags + good + usv extras) |
| USV `newbags_2021` only | **6** (benchmark) |
| USV tree including extras | **10** (6 + 4 loose under `usv/`) |
| `new_bags/out_uniform_batch` | **60** (mixed tiers) |

---

## 7. How Phase 5 uses this inventory

| Data | Phase 5 default | Later phases |
|------|-----------------|--------------|
| `newbags_2021` (6 bags) | **Yes** — paired manifests, label gen, train/val splits | Continue benchmark + reporting |
| Other `~/bags/usv/*.bag` | **No** until verified | Extraction + generalization |
| `new_bags/out_uniform_batch` | **No** until verified | Stressed/nominal proxy studies |
| Indoor / `good` corpus | **No** | Out of scope for USV reboot |

See `docs/PHASE_5_PLAN.md` for the locked training scope vs deferred data expansion.

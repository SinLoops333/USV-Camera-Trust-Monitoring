# Camera Trust-Monitoring System: Complete Project Handoff

**Date:** 2026-03-29  
**Package:** `4WD_description` (ROS Noetic)  
**Primary workspace:** `/home/sinloops/catkin_ws/src/4WD_description/`  
**Camera subsystem root:** `/home/sinloops/catkin_ws/src/4WD_description/src/camera/`

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Current Architecture](#2-current-architecture)
3. [Complete File Map](#3-complete-file-map)
4. [Current Goals and Roadmap Status](#4-current-goals-and-roadmap-status)
5. [Final Implemented State](#5-final-implemented-state)
6. [Paper Status](#6-paper-status)
7. [Known Weaknesses and Next Priorities](#7-known-weaknesses-and-next-priorities)
8. [User Preferences](#8-user-preferences)
9. [Bag and Experiment Infrastructure](#9-bag-and-experiment-infrastructure)
10. [Dependency and Path Reference](#10-dependency-and-path-reference)

---

## 1. Project Overview

### What the system is

A **real-time camera trust-monitoring and adaptation system for Unmanned Surface Vehicle (USV) perception**. The system runs on ROS Noetic and processes live or recorded camera data through a multi-stage pipeline:

1. **Segmentation + Detection Overlay** -- WaterSegNets water segmentation model + YOLOv8 object detection applied to compressed camera images.
2. **Per-frame Metric Extraction** -- ~25 numeric metrics extracted per frame (segmentation quality, detection quality, temporal consistency, pipeline timing).
3. **Trust Computation** -- A fused trust score combining:
   - Interpretable curve trust (robust z-score deviation from baseline profiles)
   - ML trust (RandomForest model predicting performance degradation)
   - Confidence-weighted fusion (ML weight modulated by stability)
4. **Alarm and Safety Policy** -- Tiered alarm levels (warn/alert/hard) with temporal persistence, driving speed-scale and fallback decisions.
5. **Profile Management** -- Multiple baseline profiles for different operating regimes (dusk, night, sunset, etc.) with automatic profile switching.
6. **Optional Online Adaptation** -- EMA-based baseline drift tracking with multi-gate safety conditions.

### Target use case

The system evaluates camera perception reliability under adverse maritime conditions (rain, fog, spray, camera shake, glare, low-light) and provides trust signals that a higher-level planner can use to adjust vehicle behavior.

---

## 2. Current Architecture

### Runtime data flow

```
[Camera bag / live feed]
    |
    v  CompressedImage on /center_camera/image_color/compressed
[camera_ai_overlay_node.py]  (WaterSeg + YOLO)
    |
    v  Image on /center_camera/image_color_ai + /center_camera/water_mask
[camera_ai_metrics_publisher_vec.py]
    |
    v  String on /camera/ai_metrics_schema + Float32MultiArray on /camera/ai_metrics_vec
    |
    +---> [camera_baseline_adapt_manager.py]
    |         |
    |         v  String on /camera/active_profile, /camera/profile_fit_scores
    |
    +---> [camera_adaptive_trust_node_vec.py]
              |
              v  Float32 on /camera/trust_final
              v  UInt32 on /camera/alarm_level, /camera/alarm_reason
              v  Float32MultiArray on /camera/trust_components
              v  CSV log to outputs/csv/live_<level>.csv
              |
              +---> [camera_safety_tier_policy.py]
                        |
                        v  UInt32 on /camera/safety_action
                        v  Float32 on /camera/speed_scale
                        v  Bool on /camera/fallback_request

    (optional) [camera_drift_profile_builder.py]
              listens to fit_scores + alarm_level
              writes new profile JSONs when sustained drift detected
```

### Node summary (6 runtime nodes)

| Node | File | Purpose |
|------|------|---------|
| camera_ai_overlay_node | `nodes/camera_ai_overlay_node.py` | WaterSeg + YOLO visual overlay |
| camera_ai_metrics_publisher_vec | `nodes/camera_ai_metrics_publisher_vec.py` | Extract ~25 per-frame metrics |
| camera_baseline_adapt_manager | `nodes/camera_baseline_adapt_manager.py` | Profile fit scoring and switching |
| camera_adaptive_trust_node_vec | `nodes/camera_adaptive_trust_node_vec.py` | Trust computation, alarms, CSV |
| camera_safety_tier_policy | `nodes/camera_safety_tier_policy.py` | Alarm -> speed/fallback mapping |
| camera_drift_profile_builder | `nodes/camera_drift_profile_builder.py` | Online candidate profile builder |

### Entry point

All nodes are launched via:

```
roslaunch 4WD_description camera_phase2_pipeline.launch [args]
```

Launch file: `/home/sinloops/catkin_ws/src/4WD_description/launch/camera_phase2_pipeline.launch`

---

## 3. Complete File Map

### 3.1 Directory structure (after restructuring)

```
src/camera/
  lib/
    adaptive_trust_engine.py       Core trust library (450 lines)
    trust_utils.py                 Shared helpers: safe_float, parse_schema,
                                   boat_present, fit_score, median_iqr (112 lines)

  nodes/
    camera_ai_overlay_node.py      WaterSeg + YOLO overlay node (572 lines)
    camera_ai_metrics_publisher_vec.py  Metric extraction node (401 lines)
    camera_adaptive_trust_node_vec.py   Trust + alarm node (437 lines)
    camera_baseline_adapt_manager.py    Profile manager node (160 lines)
    camera_safety_tier_policy.py        Safety policy node (59 lines)
    camera_drift_profile_builder.py     Drift profile builder (194 lines)

  offline/
    build_camera_dataset.py        Merge xlsx -> camera_all_runs.csv (169 lines)
    score_camera_runs.py           Baseline stats + z-scoring (216 lines)
    train_camera_residual_model.py Train RF model -> model.joblib (265 lines)
    make_camera_final_trust.py     Offline curve+ML blending (130 lines)
    test_adaptive_on_csv.py        Offline engine replay (120 lines)
    compute_alarm_threshold.py     Quantile threshold estimation (99 lines)
    compute_metric_weights.py      Composite weight estimation (206 lines)
    segment_combined_csv_by_time.py  CSV segmentation utility (69 lines)

  experiments/
    run_bag_suite.py               Unified experiment orchestrator (774 lines)
    bag_suites.yaml                Suite definitions (220 lines)
    run_normal_suite.sh            Legacy shell batch eval
    run_one_newbag_eval.sh         Legacy single-bag eval
    check_bags_for_camera_data.sh  Bag topic validation
    check_newbags_topics.sh        Newbags topic inspection

  plotting/
    plot_adaptive_results.py       Trust comparison plots
    plot_drop.py                   Drop perturbation plots
    plot_fog.py                    Fog perturbation plots
    plot_rain.py                   Rain perturbation plots
    plot_sunny.py                  Sunny/noise perturbation plots
    plots_drop/                    Generated drop plot images + CSVs
    plots_fog/                     Generated fog plot images + CSVs
    plots_rain/                    Generated rain plot images + CSVs
    plots_sunny/                   Generated sunny plot images + CSVs

  injection/
    camera.py                      Synthetic perturbation fault injector

  legacy/
    camera_trust.py                Phase-1 RGBD trust scorer (deprecated)
    camera_logger.py               Phase-1 CSV logger (deprecated)
    camera_ai_metrics_logger.py    xlsx metrics logger (deprecated)
    camera_profile_selector.py     Alternate profile picker (superseded by
                                   camera_baseline_adapt_manager.py)

  outputs/
    model.joblib                   Trained RF model (generated, not in git)
    feature_importance.csv         Feature names + importance weights
    metric_weights.yaml            Computed metric weights (if generated)
    csv/                           Per-bag trust CSVs (live_*.csv, aux_*.csv)
    state/                         Engine state snapshots (state_*.json)
    profiles/                      Baseline profile JSONs (7 profiles)
      basin.json
      ferry.json
      sunset.json
      launch.json
      night.json
      baseline_5shake.json
      baseline_21shake.json
    reports/                       Suite summary CSVs

  data/
    camera_all_runs.csv            Combined dataset from all phenomenon runs
    camera_baseline_stats.csv      Baseline statistics per metric
    camera_scored_by_run.csv       Per-run z-scores and health
    camera_trust_curve_by_level.csv Trust curve by phenomenon+level
    camera_trust_curve_by_run.csv  Trust curve per run
    camera_dataset_report.txt      Human-readable build report

  WaterSegNets/                    Vendored segmentation model code (nested .git)
    trained_models/                Contains .pth model file
    train.py, test.py, etc.        Training and evaluation code

  yolo/                            YOLO weights directory
    yolov8n.pt                     YOLOv8 nano weights

  drop/, rain/, fog/, sunny/       Legacy phenomenon data dirs (xlsx + CSVs)
  base.xlsx                        Baseline metrics spreadsheet
```

### 3.2 Launch file

**Path:** `/home/sinloops/catkin_ws/src/4WD_description/launch/camera_phase2_pipeline.launch`

Key arguments:

| Argument | Default | Purpose |
|----------|---------|---------|
| `phase2_dir` | `$(env HOME)/catkin_ws/src/4WD_description/src/camera` | Root path |
| `enable_overlay` | `true` | Toggle overlay node |
| `enable_metrics` | `true` | Toggle metrics publisher |
| `enable_profile_manager` | `true` | Toggle profile manager |
| `enable_trust` | `true` | Toggle trust node |
| `enable_safety` | `true` | Toggle safety policy |
| `enable_drift_builder` | `false` | Toggle drift builder |
| `model_path` | `$(outputs_dir)/model.joblib` | RF model path |
| `profiles_dir` | `$(outputs_dir)/profiles` | Profile JSON dir |
| `metric_weights_yaml` | `$(outputs_dir)/metric_weights.yaml` | Weights file |
| `alarm_threshold` | `0.68` | Base alarm threshold |
| `warn_threshold` | `0.70` | Warn tier threshold |
| `alert_threshold` | `0.68` | Alert tier threshold |
| `hard_threshold` | `0.60` | Hard tier threshold |
| `alarm_persist_window` | `5` | Persistence window size |
| `alarm_escalate_n` | `3` | Frames to escalate |
| `alarm_deescalate_n` | `2` | Frames to de-escalate |
| `learn_enabled` | `false` | Online adaptation toggle |
| `learn_conf_min` | `0.70` | Confidence gate |
| `learn_missing_max` | `0.05` | Missing-feature gate |
| `learn_switch_cooldown` | `30` | Post-switch cooldown frames |
| `phenomenon`, `level` | `newbags`, `eval` | Run labels |

---

## 4. Current Goals and Roadmap Status

### Original planning agent roadmap -- all 8 phases COMPLETED

#### Phase 1: Behavior-Preserving Cleanup -- COMPLETED

**What changed:**
- Extracted shared utilities into `lib/trust_utils.py`: `safe_float()`, `parse_schema()`, `boat_present()`, `fit_score()`, `median_iqr()`
- All consuming files updated to import from `trust_utils`
- Parameterized magic numbers in `_alarm_from_trust()` (hard-coded 0.70, 0.65, 0.50, 1.25 became `reason_curve_min`, `reason_ml_min`, `reason_conf_min`, `reason_badmean_max` ROS params)
- Moved `camera_profile_selector.py` to `legacy/` (superseded by `camera_baseline_adapt_manager.py`)
- Fixed hard-coded absolute paths to use `__file__`-relative or param-driven defaults
- Fixed `test_adaptive_on_csv.py` to use current `AdaptiveTrustEngine.update()` API

#### Phase 2: Confidence-Aware Fusion -- COMPLETED

**What changed in `lib/adaptive_trust_engine.py`:**

Before:
```python
trust_final = clamp((1.0 - self.beta) * trust_curve + self.beta * trust_ml, 0.0, 1.0)
```

After:
```python
beta_eff = self.beta * trust_conf
trust_final = clamp((1.0 - beta_eff) * trust_curve + beta_eff * trust_ml, 0.0, 1.0)
```

When ML predictions are unstable (low `trust_conf`), `beta_eff` drops, the curve term dominates. `beta_eff` is published in `trust_components` and logged in CSV.

#### Phase 3: Temporal Alarm Persistence / Hysteresis -- COMPLETED

**What changed in `nodes/camera_adaptive_trust_node_vec.py`:**

Added `_persist_alarm_level()` (N-of-M windowed persistence):
- Ring buffer (deque) of last `alarm_persist_window` (5) raw alarm levels
- Escalation: `alarm_escalate_n` (3) of last 5 frames at/above level
- De-escalation: count drops below `alarm_deescalate_n` (2) -- hysteresis band
- Both `raw_alarm_level` and persisted `alarm_level` logged in CSV

#### Phase 4: Unified Experiment Orchestration -- COMPLETED

**Created:**
- `experiments/run_bag_suite.py` (774 lines) -- full orchestrator
- `experiments/bag_suites.yaml` (220 lines) -- 8 suites defined

Commands: `list`, `run`, `bag`, `compare [--latex]`

Suites: `smoke_test`, `nominal_marine`, `natural_stress`, `full_regression`, `phase4_clean`, `phase4_perturbation`, `phase4_compound`, `legacy_profiles`

#### Phase 5: Folder Restructuring -- COMPLETED

Reorganized from flat `camera/` + `camera_phase2/` into `lib/`, `nodes/`, `offline/`, `experiments/`, `plotting/`, `injection/`, `legacy/`, `data/`, `outputs/`.

Launch file `phase2_dir` updated to point to `src/camera` instead of `src/camera/camera_phase2`.

#### Phase 6: Profile-Specific Thresholds -- COMPLETED

**What changed:**
- Trust node loads `alarm_thresholds` from profile JSONs via `_load_profile_thresholds()`
- Subscribes to `/camera/active_profile`, applies thresholds on profile switch
- Falls back to launch-file defaults when profile lacks custom thresholds
- Engine's `alarm_threshold` updated via `set_alarm_threshold()`

Profile JSON extended format:
```json
{
  "baseline_med": {...},
  "baseline_iqr": {...},
  "alarm_thresholds": {
    "warn_threshold": 0.72,
    "alert_threshold": 0.70,
    "hard_threshold": 0.62,
    "alarm_threshold": 0.70
  }
}
```

**NOTE:** Existing profiles do NOT yet have `alarm_thresholds` populated. Falls back to global defaults. Per-profile calibration has not been run.

#### Phase 7: Composite Metric Weight Estimation -- COMPLETED

**Created:** `offline/compute_metric_weights.py` (206 lines)

Algorithm: `raw_k = sensitivity * max(monotonicity, 0) / (variability_cv + eps)`, softened with `log(1 + raw_k)`, normalized to sum to `len(trust_metrics)`.

Outputs: `metric_weights.yaml` + `metric_weights_detail.csv`

**NOTE:** This script has NOT been run yet. Weights are still uniform 1.0.

#### Phase 8: Stronger Online Adaptation Gating -- COMPLETED

Engine accepts `learn_conf_min`, `learn_missing_max`, `learn_extra_block` (external gate). Node implements 30-frame post-switch cooldown. Five gating conditions total.

---

## 5. Final Implemented State

### 5.1 Final Trust Logic

**File:** `lib/adaptive_trust_engine.py`

**Components:**

1. **trust_curve** = `exp(-bad_mean / curve_k)` where `curve_k=2.50`
   - 6 trust metrics: `mask_iou_prev`, `mask_flip_frac`, `shore_std_ema`, `water_edge_density`, `boat_best_conf`, `boat_track_iou_prev`
   - Per-metric polarity: +1 (higher=healthier), -1 (lower=healthier), 0 (bidirectional)
   - Per-metric weights (default 1.0, overridable)

2. **trust_ml** = RF model output clamped [0,1]

3. **trust_conf** = `clamp(1 - MAD/conf_mad_scale, 0, 1)` over last 200 frames
   - `conf_mad_scale` = 0.10

4. **Fusion:** `beta_eff = beta * trust_conf; trust_final = (1-beta_eff)*curve + beta_eff*ml`
   - `beta` = 0.30

### 5.2 Final Alarm Logic

**File:** `nodes/camera_adaptive_trust_node_vec.py`

Stage 1 -- Raw per-frame:
- level 0: trust_final >= 0.70
- level 1 (warn): trust_final < 0.70
- level 2 (alert): trust_final < 0.68
- level 3 (hard): trust_final < 0.60

Reason bitmask: bits 0-2 for level, bits 3-6 for component flags.

Stage 2 -- N-of-M persistence:
- Window=5, escalate=3, de-escalate=2
- Hysteresis prevents chatter

### 5.3 Final Profile Logic

**File:** `nodes/camera_baseline_adapt_manager.py`

- Fit score: `1/(1 + mean_abs_z)`
- Switching: margin 0.05, min interval 3.0s
- 7 profiles: basin, ferry, sunset, launch, night, baseline_5shake, baseline_21shake
- Active profile drives threshold selection in trust node

### 5.4 Final Adaptation Logic

- EMA alpha=0.02 on baseline_med and baseline_iqr
- 5 gates: curve>=0.70, conf>=0.70, missing<=0.05, no alarm, no recent switch (30 frames)
- `learn_allowed` logged per frame

### 5.5 Final Experiment Logic

- `run_bag_suite.py`: YAML-driven, timestamped runs, metadata.json, per-bag summaries, combined CSV, cross-run comparison with LaTeX
- 8 predefined suites covering nominal, stress, perturbation, compound categories

---

## 6. Paper Status

### What the paper currently says

Not directly inspected in this session. Based on the codebase, the paper likely describes:
- Synthetic perturbation sensitivity analysis (drop/rain/fog/sunny)
- Trust-metric selection and baseline-normalization
- Multi-regime profile management
- Experimental evaluation on real USV bags

### What parts may be outdated

1. **Fusion formula** -- now confidence-aware (`beta_eff = beta * conf`)
2. **Alarm logic** -- now has N-of-M persistence/hysteresis
3. **Folder paths** -- restructured from flat to organized layout
4. **Adaptation gating** -- 5 conditions instead of 2
5. **Any results tables** -- may not reflect current system behavior

### What sources are attached

- Bags: `/home/sinloops/bags/usv/` (originals), `~/bags/usv/newbags_2021/` (marine eval), `~/bags/new_bags/out_uniform_batch/0good/` (39 phase-4 bags)
- Phase-4 artifacts: `phase4_logs/` with per-bag CSVs, summaries, rankings, plots

### Citation setup

- `run_bag_suite.py compare --latex` generates LaTeX booktabs tables
- No BibTeX file inspected in this session

---

## 7. Known Weaknesses and Next Priorities

### Priority 1: Paper Synchronization

- Verify every equation against current code
- Update fusion formula description
- Update alarm logic description
- Re-run experiments for updated tables/figures
- Run `full_regression` suite for new baseline

### Priority 2: Whole-Project Weakness Analysis

**Code exists but NOT exercised:**
- `compute_metric_weights.py` never run -- weights are uniform 1.0
- Profile JSONs lack `alarm_thresholds` -- global fallback in effect
- `compute_alarm_threshold.py` not run per-profile
- Training pipeline not re-run post-restructuring

**Architectural concerns:**
- Trust node saves state JSON every frame (expensive I/O)
- Overlay node has fragile `sys.modules` shims for SMP
- 300-frame calibration window (~10s) produces no trust output
- Profile switching may cause baseline discontinuities

**Missing capabilities:**
- No automated threshold calibration workflow
- No automated profile building workflow  
- No CI integration test
- No ground truth for alarm correctness

### Priority 3: Further Experiments

1. Run `full_regression` suite for post-refactoring baseline
2. Compare against any pre-refactoring results
3. Run `compute_metric_weights.py` after obtaining scored CSVs
4. Run per-profile threshold calibration
5. Test with `learn_enabled:=true` on nominal bags
6. Run `phase4_perturbation` + `phase4_compound` for paper

---

## 8. User Preferences

1. Complete paper sections -- full text, not outlines
2. Full updated code files -- prefer full-file rewrites over snippets
3. Audit-first, verify against code -- always read actual files first
4. Do not re-plan completed phases -- phases 1-8 are done
5. Do not make broad destructive changes -- stage everything
6. Preserve runtime behavior unless explicitly approved
7. Agent-controlled testing via experiment orchestrator
8. Concrete file-level observations, not abstract advice
9. Paper reproducibility -- preserve all experiment metadata
10. Approval gates -- ask before behavior changes

---

## 9. Bag and Experiment Infrastructure

### 9.1 Available bags

**Original:** `/home/sinloops/bags/usv/` -- basin, ferry, sail, sunset_ride + newbags_2021/

**Phase-4:** `/home/sinloops/bags/new_bags/out_uniform_batch/0good/` -- 39 bags

### 9.2 Classification

**Nominal:** dusk_barge, dusk_mooring, move_pass_launch, night_bridge, night_tanker, 70clear, basin, ferry, sunset_ride

**Natural stress:** dusk_party_glare

**Rain:** 33rain, 37rain, 38rain, 43rain, 58rain, 60rain, 61rain

**Fog:** 47fog, 64fog

**Shake:** 28shake, 30shake, 54shake, 6shake, 65boat_shake, 69shake, 99shake, 106shake

**Compound:** 62rain_shake, 32bump_rain, 48shake_fog, 49boat_fog, 52spray_boat_shake, 53spray_boat, 67spray_boat, 68boat_spray

**Unlabeled:** 100, 102-110, 55, 71, 75, 86, 97, 98

### 9.3 Running experiments

```bash
source ~/catkin_ws/devel/setup.bash
cd ~/catkin_ws/src/4WD_description/src/camera/experiments

./run_bag_suite.py list
./run_bag_suite.py run smoke_test --dry-run
./run_bag_suite.py run nominal_marine --tag baseline_v1
./run_bag_suite.py run full_regression --tag my_experiment
./run_bag_suite.py bag ~/bags/usv/newbags_2021/dusk_barge.bag
./run_bag_suite.py compare <run_a> <run_b> --latex
```

---

## 10. Dependency and Path Reference

### 10.1 Critical paths

| What | Path |
|------|------|
| Launch file | `launch/camera_phase2_pipeline.launch` |
| Trust engine | `src/camera/lib/adaptive_trust_engine.py` |
| Trust utils | `src/camera/lib/trust_utils.py` |
| RF model | `src/camera/outputs/model.joblib` |
| Feature list | `src/camera/outputs/feature_importance.csv` |
| Profile dir | `src/camera/outputs/profiles/` |
| WaterSeg model | `src/camera/WaterSegNets/trained_models/model_Linknet_mobilenet_v2_DiceLoss_best_model40.pth` |
| YOLO weights | `src/camera/yolo/yolov8n.pt` |
| Bag suites | `src/camera/experiments/bag_suites.yaml` |
| Experiment orchestrator | `src/camera/experiments/run_bag_suite.py` |

### 10.2 ROS topics (must remain stable)

| Topic | Type | Publisher | Subscriber(s) |
|-------|------|-----------|---------------|
| `/center_camera/image_color/compressed` | CompressedImage | bag/camera | overlay |
| `/center_camera/image_color_ai` | Image | overlay | metrics |
| `/center_camera/water_mask` | Image | overlay | metrics |
| `/camera/ai_metrics_schema` | String | metrics | trust, mgr, drift |
| `/camera/ai_metrics_vec` | Float32MultiArray | metrics | trust, mgr, drift |
| `/camera/trust_final` | Float32 | trust | external |
| `/camera/alarm_level` | UInt32 | trust | safety, mgr, drift |
| `/camera/alarm_reason` | UInt32 | trust | external |
| `/camera/trust_components` | Float32MultiArray | trust | external |
| `/camera/active_profile` | String | mgr | trust |
| `/camera/profile_fit_scores` | String | mgr | drift |
| `/camera/profile_switch` | String | mgr | external |
| `/camera/safety_action` | UInt32 | safety | external |
| `/camera/speed_scale` | Float32 | safety | external |
| `/camera/fallback_request` | Bool | safety | external |

### 10.3 Import chain

```
nodes/camera_adaptive_trust_node_vec.py
  -> from adaptive_trust_engine import AdaptiveTrustEngine
       -> from trust_utils import safe_float, boat_present

nodes/camera_baseline_adapt_manager.py
  -> from trust_utils import safe_float, fit_score

nodes/camera_drift_profile_builder.py
  -> from trust_utils import parse_schema, median_iqr

offline/test_adaptive_on_csv.py
  -> from adaptive_trust_engine import AdaptiveTrustEngine
```

**PYTHONPATH note:** `src/camera/lib/` must be importable. Catkin handles this for `rosrun`/`roslaunch`. For direct offline scripts, ensure lib dir is on the path.

---

## End of Handoff Document

For the new agent: start by reading this document, then verify against actual files. Run `smoke_test` suite to confirm pipeline works. Proceed with paper synchronization as Priority 1.

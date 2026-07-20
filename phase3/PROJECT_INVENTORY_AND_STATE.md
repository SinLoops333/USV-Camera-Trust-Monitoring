# PROJECT_INVENTORY_AND_STATE.md

**Generated:** 2026-04-19
**Scope:** Camera-trust / reliability project under `~/catkin_ws/src/4WD_description/src/camera/` (active work in `camera_phase3_restart/`).
**Purpose:** Single authoritative handoff document for future Cursor agents and ChatGPT sessions. Inventory + current-state snapshot only. Does NOT prescribe new Cursor rules; those come later and this report is the input to that step.

> **Conventions used below:**
> - All relative paths are resolved under `~/catkin_ws/src/4WD_description/src/camera/camera_phase3_restart/` unless a path begins with `~/` or `/`.
> - "Active" = part of the current default runtime/eval pipeline.
> - "Baseline" = retained, runnable, not the default.
> - "Legacy" = Phase 2 or earlier; kept read-only, not part of Phase 3 runtime.
> - "Deferred" = deliberately not done yet.

---

## 1. Project summary

### 1.1 What this project is

A research workspace for a **camera-side reliability / trust system** on an Unmanned Surface Vehicle (USV), running on ROS Noetic in the `4WD_description` package. The long-term goal is **proposal-conditioned reliability estimation** for maritime camera perception, with an explicit path toward uncertainty-aware multimodal detection.

The repository contains three logical layers, all still present on disk:

1. **Phase 2 legacy system** (under `~/catkin_ws/src/4WD_description/src/camera/`)
   - Heuristic camera trust, directional trust curve, profile/calibration, alarm/safety-tier logic.
   - Still the "baseline / reference" narrative; not part of the active Phase 3 runtime.
   - See `PROJECT_HANDOFF.md` at `~/catkin_ws/src/4WD_description/src/camera/PROJECT_HANDOFF.md` (dated 2026-03-29) for the pre-restart handoff.

2. **Multivariate / statistical validation layer**
   - Mahalanobis / PCA / GMM / covariance / threshold-style analysis under `offline/` and `outputs/multivariate_analysis/`, `outputs/mv_satellites/`.
   - Used as a paper "proof" layer (validation diagnostic), not as the active runtime.
   - Intended to be cited in the paper narrative but not to drive the final architecture.

3. **Phase 3 restart** (under `camera_phase3_restart/`)
   - Active forward architecture.
   - Structurally inspired by **Feng et al. 2020** (*Leveraging Uncertainties for Deep Multi-Modal Object Detection in Autonomous Driving*): **proposal branch + complementary context branch + proposal-conditioned reliability / fusion**, with **room for probabilistic extensions** that are currently hooks only.
   - **This is where all current engineering and evaluation happens.**

### 1.2 Why Phase 3 restart exists

Phase 2 mixed detection, segmentation, heuristics, temporal trust, calibration, and alarming into one tangled pipeline. Restarting under `camera_phase3_restart/` decouples:

- proposal generation (detector / open-vocab) from
- context modelling (binary water mask from semantic segmenter) from
- proposal-aligned features and
- proposal-conditioned reliability classification with uncertainty hooks.

It also forces **clean manifests** (`paired/schemas/`), **per-frame JSON branch outputs**, and a **single active operating point** so evaluation is reproducible.

### 1.3 Paper alignment — what is actually claimed

- Phase 3 **emulates** the paper's decomposition (proposal + context + proposal-conditioned fusion + explicit extension points for probabilistic outputs).
- Phase 3 does **NOT** reproduce every training detail, loss, or uncertainty parameterization from the paper.
- Currently implemented uncertainty = **MC dropout on the reliability head only**. Proposal-branch variance, learned-logit variance, and full fusion posteriors are **planned hooks, not implemented** (see `docs/PROBABILISTIC_EXTENSION.md`).
- The project goal, as scoped today, is a **practical maritime/camera analogue** that can later support stronger uncertainty modelling.

---

## 2. Current state summary

### 2.1 What is active (default runtime)

| Component | Value |
|---|---|
| Proposal branch | **Grounding DINO** (HF `IDEA-Research/grounding-dino-tiny`) via `paired/adapters/grounding_dino_hf.py` |
| Context branch | **Mask2Former** (`facebook/mask2former-swin-tiny-ade-semantic`) via `paired/adapters/hf_ade_semantic_water_adapter.py` |
| Paired stack config | `configs/paired_stack.yaml` |
| Proposal cleanup | **ON** by default (`proposal_cleanup.enabled: true`, same-class greedy dedup, `contain_min_ratio=0.92`, `duplicate_iou_min=0.65`, `contain_min_area_px=400`) |
| Labels | **Proxy v2.0 on the DINO+Mask2Former manifest**: `data/labels/reliability_proxy_v2_dino_mask2former.jsonl` (spec: `configs/label_spec_reliability_v2.yaml`) |
| Feature vector | **14-D** handcrafted including **3 context–geometry interaction terms** (`paired/fusion/fusion_head.py` `pair_to_feature_vector`) |
| Checkpoint (active) | `outputs/phase5_reliability/run_interactfeat_v20_20260416/checkpoint_best_pr_auc.pt` (selection criterion `max_val_pr_auc`, epoch 6) |
| Runtime threshold (active) | **≈ 0.8823** (`max_min_precision_recall`), **NOT 0.5** and **NOT min-BCE** |
| Operating-point pointer | `configs/active_reliability_operating_point.json` + doc `docs/ACTIVE_RELIABILITY_OPERATING_POINT.md` |
| Runtime entry | `runtime/packaged_reliability_entry.py`, `runtime/score_aligned_record_cli.py` |
| ROS bridge nodes | `~/catkin_ws/src/4WD_description/nodes/camera_phase3_reliability_node.py`, `camera_phase3_live_aligned_producer_node.py`, `camera_phase3_bag_eval_collector_node.py`, `camera_phase3_aligned_path_replay_node.py` |
| Bag-eval driver | `scripts/run_phase3_bag_eval.sh` (single-bag / protocol-aware) |
| Bundle driver | `scripts/run_phase3_benchmark_bundle.sh` (sparse, multi-bag evidence bundle) |
| Evidence packager | `scripts/package_phase3_evidence_bundle.py` |

### 2.2 What is complete (decisions and artifacts that are settled)

- **Detector bottleneck study** — YOLO11 produced zero detections on ~48% of the 240-frame benchmark → Grounding DINO became the active proposal branch.
  Evidence: `experiments/detector_coverage_diagnostic/outputs/report/`, `docs/DECISION_SUMMARY_DETECTOR_BOTTLENECK.md`.
- **Manual detector comparison** (36 stratified samples) — 30 DINO-better, 5 YOLO-better, 1 both, 0 neither.
  Evidence: `experiments/manual_eval_detector_quality/output/labels/manual_scores.jsonl` (36 lines), `docs/DECISION_PRIMARY_PROPOSAL_GROUNDING_DINO.md`.
- **Context ablation** — Mask2Former beat SegFormer and legacy_waterseg under DINO proposals on PR-AUC, precision/recall at 0.5, and MC variance.
  Evidence: `outputs/phase5_context_ablation/{mask2former,segformer,waterseg}/`, `docs/DECISION_DEFAULT_CONTEXT_MASK2FORMER.md`.
- **Labels v2.1 tested and rejected as default** — kept as ablation (`data/labels/reliability_proxy_v2_1_dino_mask2former.jsonl`, `outputs/phase5_reliability_v2_1_mask2former/`).
- **Dual checkpointing** — `checkpoint_best.pt` (min-BCE) and `checkpoint_best_pr_auc.pt` both saved per run; PR-AUC is active.
- **Interaction features added** — base 10 + alignment dict (1) + 3 interaction terms = 14-D input.
- **Threshold calibration** — `outputs/phase5_reliability/run_interactfeat_v20_20260416/threshold_calibration_standalone.json` (3260 thresholds swept). Alternatives (`max_val_f1`=0.98, `min_precision_0.5_max_recall`≈0.908) recorded in `configs/active_reliability_operating_point.json` → `alternate_calibration_options`.
- **Active operating point packaged** — `configs/active_reliability_operating_point.json` + `runtime/packaged_reliability_entry.py` with a stderr startup banner; no silent fallback to min-BCE / 0.5.
- **ROS reliability bridge + bag-driven E2E** — launches under `~/catkin_ws/src/4WD_description/launch/camera_phase3_bag_e2e.launch`, `camera_phase3_bag_eval_session.launch`, `camera_phase3_live_e2e.launch`, `camera_phase3_reliability.launch`, `camera_phase3_reliability_smoke.launch`.
- **Multi-bag eval driver + summarizer + evidence-bundle packager** — `scripts/run_phase3_bag_eval.sh`, `scripts/summarize_phase3_bag_eval.py`, `scripts/package_phase3_evidence_bundle.py`.
- **Six-bag benchmark bundle** — `test/run_benchmark_full_20260416/` (pre-cleanup) and `test/run_benchmark_full_cleanup_20260417/` (cleanup ON).
- **Threshold-sensitivity analysis** — `test/run_benchmark_full_20260416/threshold_sensitivity/` (per-bag + aggregate threshold curves, heatmap).
- **Manual adjudication packet** — 15 events, corrected to include **full DINO proposal overlays** (not just scored panels).
  Path: `test/run_benchmark_full_20260416/manual_adjudication_packet/`. Labels have been partially filled in `sheets/adjudication_label_sheet.csv` (15 rows).
- **Conservative DINO proposal cleanup implemented** inside the real proposal path — `paired/adapters/dino_proposal_cleanup.py`, consumed by `GroundingDinoHFAdapter`.
- **Cleanup survived small A/B + full six-bag check** — `test/run_cleanup_ab_night_bridge_20260416/` (slice A/B) and `test/run_benchmark_full_cleanup_20260417/` (full six-bag with diff vs baseline).
- **Night_bridge sparse evaluation was shown to be noisy** and **eval protocol was standardized** (see §14).
- **Dense six-bag characterize reference** — `test/run_characterize_sixbag_active_20260419/` (`summary/CHARACTERIZE_SIXBAG_FINDINGS.md`, `summary/characterize_sixbag_summary.json`).
- **Regime diagnosis** for that run — `diagnostics/REGIME_DIAGNOSIS_FINDINGS.md`, `diagnostics/regime_diagnosis_summary.json`.
- **Stratified manual regime review** — `manual_regime_review_packet/` (review scripts: `scripts/build_manual_regime_review_packet.py`, `scripts/run_manual_regime_review.py`); completed analysis in `manual_regime_review_packet/analysis/` (`MANUAL_REVIEW_FINDINGS.md`, `manual_review_summary.json`).
- **Proxy-label recalibration study** — `docs/PROXY_LABEL_RECALIBRATION_STUDY.md` + `docs/proxy_recalibration_study_tables/`.
- **Cross-modal literature + audit** — `docs/CROSS_MODAL_CONSISTENCY_LITERATURE_AND_AUDIT_PLAN.md`; runnable audit `scripts/audit_cross_modal_consistency.py`; artifacts `cross_modal_audit/`.
- **v2–human–cross-modal crosswalk** — `scripts/build_v2_human_cross_modal_crosswalk.py`; artifacts `v2_human_cross_modal_crosswalk/` (see `V2_HUMAN_CROSS_MODAL_CROSSWALK_FINDINGS.md`, `crosswalk_summary.json`).

### 2.2b Canonical six-bag evidence chain (2026-04-19)

Single folder: `test/run_characterize_sixbag_active_20260419/`. Read in order: `summary/` → `diagnostics/` → `manual_regime_review_packet/analysis/` → `cross_modal_audit/` → `v2_human_cross_modal_crosswalk/`. Project-control pointer: `docs/PHASE3_CURRENT_HANDOFF_SYNC.md`.

### 2.3 What is active / in progress right now

- **Phase 3 is active** with the default stack in §2.1 unchanged.
- **Characterize vs light protocol split** is live in `scripts/run_phase3_bag_eval.sh` (`--protocol characterize` default 1.0 Hz; `--protocol light` default 0.2 Hz; launch file default stays 0.2 Hz).
- **Canonical characterize references:** `test/run_night_bridge_characterize_reference_20260417/` (night_bridge-only diffs) and `test/run_characterize_sixbag_active_20260419/` (all six bags under the active stack).
- **Label-target work** is at **spec drafting** for v3: the **next** file to add is `configs/label_spec_reliability_v3.yaml` (**YAML spec only**). **Do not** generate v3 JSONL, retrain, or change τ until that spec is reviewed and approved.

### 2.4 Immediate next action (inferred from filesystem)

1. **Draft** `configs/label_spec_reliability_v3.yaml` (**spec only**), grounded in `docs/PROXY_LABEL_RECALIBRATION_STUDY.md`, `docs/CROSS_MODAL_CONSISTENCY_LITERATURE_AND_AUDIT_PLAN.md`, `cross_modal_audit/`, and `v2_human_cross_modal_crosswalk/` (respect **`nearest_manifest_distance`**).
2. Treat `test/run_night_bridge_characterize_reference_20260417/` as the canonical characterize reference for **night_bridge-only** diffs; use `test/run_characterize_sixbag_active_20260419/` for **all-bag** context and future v2 vs v3 comparisons.
3. Use `scripts/run_phase3_bag_eval.sh` (characterize / 1.0 Hz) for focused single-bag studies and `scripts/run_phase3_benchmark_bundle.sh` (light / 0.2 Hz) for comparable multi-bag bundles.
4. Do **not** tune cleanup thresholds. Do **not** change the packaged runtime threshold. Do **not** retrain. Do **not** overwrite v2 label JSONL or re-run full bag benchmarks casually.

### 2.5 Intentionally deferred

- Uncertainty beyond MC dropout on the reliability head (no proposal-regression variance, no class-logit variance, no learned fusion posterior).
- Expansion beyond the six-bag `newbags_2021` corpus (bag inventory lists additional USV bags + `new_bags/out_uniform_batch`, **topic-unverified**).
- Full human-truth evaluation (current labels are **proxy**).
- Label recalibration under DINO + Mask2Former beyond what v2.0 currently encodes; v2.1 was tested and left non-default.
- Any full reproduction of Feng et al. 2020.

### 2.6 Anti-assumption

This project is **no longer** waiting for the old manual YOLO-vs-DINO detector scoring step. That step is **complete** (36/36 samples labeled; DINO promoted). Any document or agent behaviour implying "we still need to score detectors" is **stale**.

---

## 3. Legacy Phase 2 reference (`~/catkin_ws/src/4WD_description/src/camera/`)

This folder is kept intact as baseline/reference. Do not overwrite.

| Path | Role | Current relevance |
|---|---|---|
| `PROJECT_HANDOFF.md` | 2026-03-29 pre-restart project handoff (ToC: project overview, architecture, file map, goals, final state, paper status, etc.) | Historical handoff; mostly superseded by Phase 3 docs. Still useful for Phase 2 trust/calibration narrative. |
| `nodes/` | Phase 2 ROS nodes: `camera_adaptive_trust_node_vec.py`, `camera_ai_metrics_publisher_vec.py`, `camera_ai_overlay_node.py`, `camera_baseline_adapt_manager.py`, `camera_drift_profile_builder.py`, `camera_safety_tier_policy.py` | Legacy runtime. Not part of Phase 3 bag-eval. |
| `lib/` | `adaptive_trust_engine.py`, `reliability_streams.py`, `trust_utils.py` | Legacy trust-engine / directional trust curve / reliability stream smoothing utilities. Reference for paper narrative. |
| `legacy/` | `camera_ai_metrics_logger.py`, `camera_logger.py`, `camera_profile_selector.py`, `camera_trust.py` | Even older Phase 2 predecessor. |
| `offline/` | `build_camera_dataset.py`, `compute_alarm_threshold.py`, `compute_metric_weights.py`, `make_camera_final_trust.py`, `multivariate_satellites.py`, `multivariate_trust_analysis.py`, `score_camera_runs.py`, `segment_combined_csv_by_time.py`, `test_adaptive_on_csv.py`, `train_camera_residual_model.py` | **Multivariate validation layer** (Mahalanobis / PCA / GMM / covariance analysis) + alarm-threshold + metric-weight training. Paper-narrative artifacts. |
| `experiments/` | `analyze_stage2.py`, `bag_suites.yaml`, `check_bags_for_camera_data.sh`, `check_newbags_topics.sh`, `run_bag_suite.py`, `run_normal_suite.sh`, `run_one_newbag_eval.sh`, `run_stage2.py` | Legacy bag suite harness. Distinct from Phase 3 bag-eval. |
| `outputs/` | `csv/`, `feature_importance.csv`, `live_basin.csv`, `live_ferry.csv`, `live_sunset_ride.csv`, `metric_weights_detail.csv`, `metric_weights.yaml`, `model.joblib`, `multivariate_analysis/`, `mv_satellites/`, `profiles/` (`basin.json`, `ferry.json`, `launch.json`, `night.json`, `sunset.json`), `reports/`, `state/`, `state_basin.json`, `state_ferry.json`, `state_sunset_ride.json` | Legacy profile/calibration and multivariate analysis outputs. |
| `plotting/` | Per-condition plot scripts (`plot_drop.py`, `plot_fog.py`, `plot_rain.py`, `plot_sunny.py`, `plot_adaptive_results.py`) + `plots_{drop,fog,rain,sunny}/` | Legacy plot generators. |
| `paper_sections/` | `00_paper_audit_report.txt`, `INDEX.txt`, and `sec_*.txt` for alarm/safety, bibliography, discussion/limitations, experimental methodology, figures/tables, metric weighting, multivariate diagnostic, online adaptation, profile management, results, system architecture, threshold calibration, trust framework | Paper-section drafts from Phase 2 / multivariate narrative. |
| `WaterSegNets/` | Legacy LinkNet water-segmentation assets: `convert_mlmodel.py`, `convert_onnx.py`, `dataset_reshaped_256-256/`, `dataset_reshaped_480-320/`, `display_coreml.py`, `linknet-resnet18-log.txt`, `local_albumentations.py`, `mlmodel_files/`, `onnx_files/`. | Source of the "legacy_waterseg" model; adapter in Phase 3 is `paired/adapters/legacy_waterseg_adapter.py`. Not yet verified whether every model weight path still resolves — **needs verification if legacy_waterseg is rerun**. |
| `yolo/` | `yolov8m.pt`, `yolov8n.pt`, `yolov8s.pt` | Legacy YOLOv8 weights. **Not** the Phase 3 YOLO baseline (which uses `yolo11n.pt` / `yolo26n.pt` under `camera_phase3_restart/models/yolo_weights/`). |
| `config/` | `detection_groups_phase1.yaml`, `trust_phase1.yaml` | Legacy detection-group / trust-weight config. |
| `base.xlsx` | Legacy spreadsheet. | Historical. |
| `camera_phase2/` | Contains only `__pycache__/` on disk today — **marked as not found / needs verification** for real source. |
| `data/`, `drop/`, `fog/`, `rain/`, `sunny/`, `injection/camera.py` | Legacy data drop-ins and injection harness. | Historical. |

### 3.1 Phase 3 dependencies on Phase 2

- `paired/adapters/legacy_waterseg_adapter.py` reads the LinkNet water segmenter shipped from `~/catkin_ws/src/4WD_description/src/camera/WaterSegNets/` (or a Phase 2 compatible checkpoint). **Path resolution not audited in this inventory** — mark as "needs verification if legacy_waterseg context branch is re-exercised."
- Phase 3 launches live under the **same ROS package** (`4WD_description`) as Phase 2 nodes, so they share `~/catkin_ws/src/4WD_description/launch/` and `nodes/`. Phase 2 and Phase 3 ROS nodes coexist in `nodes/`; Phase 3 nodes are prefixed `camera_phase3_*`.

---

## 4. Active Phase 3 restart structure (`camera_phase3_restart/`)

Top-level tree (high-signal only):

```
camera_phase3_restart/
  README.md                           # entry quick-start
  PROJECT_PLAN.md                     # Phase 3 scope doc (benchmark-first)
  PROJECT_INVENTORY_AND_STATE.md      # THIS DOCUMENT
  .gitignore
  configs/         # YAMLs + active operating-point JSON (see §5 / §7 / §9)
  paired/          # schemas, adapters, alignment, fusion, pipelines
  training/        # Phase 5 training/eval/MC-dropout/labels
  runtime/         # packaged runtime entry + scoring CLI
  scripts/         # bag-eval, bundle, summary, cleanup A/B, manual packet
  docs/            # architecture, decision, plan, operating-point docs
  data/            # frames, manifests, branch outputs, paired, labels
  outputs/         # training runs, live runtime, context-ablation, iou baseline
  experiments/     # detector_coverage_diagnostic/, manual_eval_detector_quality/
  test/            # benchmark + characterize + cleanup-variance run bundles
  models/          # per-track infer.py for offline tracks (legacy_waterseg,
                   # yolo11, yolo26, segformer, mask2former) + yolo_weights/
  environments/    # pip hint: requirements-phase3.txt; SETUP_LOG_20260415.md
  logs/            # run_all_20260415_184823.log (one file)
  summaries/       # PHASE_5_STATUS.md, STATUS_TABLE.md, BENCHMARK_REPORT.md,
                   # COMPARISON_TABLE.md, REPAIR_PASS_REPORT.md, track_*.md
  reference_notes/ # OLD_WORKSPACE_INSPECTION.md, bag_inspect_report.json
```

### 4.1 `configs/`

All YAMLs + operating-point JSON live here. Enumerated in §7.3. **Active:** `paired_stack.yaml`, `phase5_reliability_train.yaml`, `active_reliability_operating_point.json`, `benchmark.yaml`. **A/B:** `paired_stack_cleanup_ab_off.yaml`. **Baselines:** `paired_stack_yolo11_baseline.yaml`, `paired_stack_dino_legacy_waterseg_baseline.yaml`, `context_ablation/*`, `phase5_context_ablation_*.yaml`, `phase5_reliability_train_yolo11_baseline.yaml`, `phase5_reliability_train_v2_1_mask2former.yaml`, `phase5_iou_baseline.yaml`, `phase5_train.yaml`, `extraction.yaml`, `label_spec_reliability_v*.yaml`. **Do not re-edit** active configs without recording rationale.

### 4.2 `paired/`

Proposal/context schemas, adapters, alignment, fusion scaffold, and pipelines. See §8 for the full inventory. **Active code.** Adapters are modular; new proposal/context implementations are plug-ins via the factories.

### 4.3 `training/`

Phase 5 primary (reliability classification + MC dropout) and auxiliary (IoU regression).
- `train.py` / `train_reliability.py` / `train_iou_baseline.py` — entry points.
- `dataset.py`, `dataset_reliability.py` — dataset classes.
- `features.py` — handcrafted vector construction (tie-in with `paired/fusion/fusion_head.py`).
- `model.py` — `ReliabilityFusionMLP` + `HeteroscedasticFusionMLP`.
- `mc_dropout.py` — stochastic forwards.
- `reliability_operating_point.py` — `PackagedReliabilityRuntime` (used by `runtime/`).
- `eval_reliability_operating_point.py` — eval CLI for the packaged point.
- `score_reliability_manifest.py` — batch scoring over a manifest.
- `common.py`, `config_utils.py` — shared utilities.
- `labels/generate_reliability_labels.py` — **only** supported label generator; consumes `configs/label_spec_reliability_v*.yaml`.

### 4.4 `runtime/`

Deploy / online-facing wrappers:
- `packaged_reliability_entry.py` — `open_packaged_reliability()`; single call site with stderr banner.
- `score_aligned_record_cli.py` — CLI to score one aligned `ProposalContextPair` JSON.

### 4.5 `scripts/`

Operational shell + Python drivers (full list in §13 and §19).

### 4.6 `docs/`

Architecture, phase plan, active operating point, decision records (see §5).

### 4.7 `data/`

Frames, manifests, branch outputs, paired manifests, aligned records, labels. See §6.

### 4.8 `outputs/`

Training runs (reliability, IoU baseline, context ablations, v2.1 variant, YOLO11 baseline), offline-track overlays (legacy_waterseg, segformer, mask2former, yolo11, yolo26), and the per-bag-eval `ros_live_runtime/` scratch area that every run copies under `test/run_*/raw/ros_live_runtime/`.

### 4.9 `experiments/`

- `detector_coverage_diagnostic/` — YOLO11 vs DINO coverage diagnostic; writes `outputs/report/yolo11_vs_grounding_dino_comparison.json`, `outputs/report/comparison_tables.md`, `outputs/overlays_curated/`, and `outputs/proposals_grounding_dino_supplement/`.
- `manual_eval_detector_quality/` — keyboard scoring UI: `stratify_subset.py`, `run_manual_eval.py`, `analyze_manual_labels.py`, `config.yaml`, `output/subset_manifest.json` (36 samples), `output/labels/manual_scores.{jsonl,csv}` (36 rows, **complete**).

### 4.10 `test/`

Evidence-bundle run folders — §13.

---

## 5. Important docs

All under `docs/` unless noted. Current = reflects the active system today; stale = older doc still accurate in parts but superseded by later ones.

| Doc | What's in it | Read when | Currency |
|---|---|---|---|
| `docs/ARCHITECTURE_SPEC.md` | Paired proposal + context + fusion architecture; swapping layers; paper alignment statement. | Any architecture change or onboarding. | **Current.** |
| `docs/PHASE_5_PLAN.md` | Course-corrected Phase 5 spec: primary = reliability classification w/ MC dropout; auxiliary = IoU regression; label generation rules; bag scope. | Before training or label-spec changes. | **Current.** |
| `docs/PROBABILISTIC_EXTENSION.md` | Where uncertainty lives today (MC dropout on reliability head) and planned hooks (proposal variance, class logits, fusion posterior). | Before extending uncertainty. | **Current.** |
| `docs/ACTIVE_RELIABILITY_OPERATING_POINT.md` | Why PR-AUC checkpoint + calibrated threshold (≈0.8823); table of alternatives; artifact locations. | Before changing threshold / checkpoint / eval. | **Current.** |
| `docs/BAG_INVENTORY.md` | Canonical six-bag `newbags_2021` set + additional USV + `new_bags/out_uniform_batch` (topic-unverified). | Any bag-scope expansion. | **Current.** |
| `docs/DECISION_SUMMARY_DETECTOR_BOTTLENECK.md` | YOLO11 zero-det rate and coverage evidence; DINO coverage delta. | Historical context for detector switch. | **Current** (updated 2026-04-16 note that DINO is active). |
| `docs/DECISION_PRIMARY_PROPOSAL_GROUNDING_DINO.md` | Manual-eval counts (30/5/1/0) and promotion rationale. | Historical context for detector switch. | **Current.** |
| `docs/DECISION_DEFAULT_CONTEXT_MASK2FORMER.md` | Context ablation result; recalibration heads-up for labels under Mask2Former geometry. | Historical context for context-branch switch. | **Current.** |
| `docs/EXPERIMENT_DETECTOR_BOTTLENECK_PLAN.md` | Original plan for the detector-bottleneck experiment. | Historical; referenced by the decision docs above. | Superseded — plan executed. |
| `docs/PHASE_SCAFFOLD_SUMMARY.md` | Scaffold readiness checklist at 2026-04-15 (pre-promotion of DINO / Mask2Former as defaults). | Historical. | **Partially stale** — the "Active stack" line still reads `DINO + legacy_waterseg`; supersede via `ARCHITECTURE_SPEC.md` and `paired_stack.yaml`. |
| `summaries/PHASE_5_STATUS.md` | Phase 5 snapshot: primary/auxiliary tasks, artifacts, data corpus. | Any training decision. | **Current.** |
| `summaries/STATUS_TABLE.md` | Offline-track triage (legacy_waterseg WORKING; yolo11/yolo26/segformer/mask2former PARTIALLY WORKING). | Before running a legacy track. | Current for the **offline tracks**; not the paired runtime story. |
| `summaries/BENCHMARK_REPORT.md`, `COMPARISON_TABLE.md`, `REPAIR_PASS_REPORT.md`, `track_*.md` | Offline-track benchmark writeups. | Historical narrative. | Historical — pre-paired-stack focus. |
| `reference_notes/OLD_WORKSPACE_INSPECTION.md` | Inspection of Phase 2 workspace + bag topics. | Legacy onboarding. | **Current** for legacy context. |
| `reference_notes/bag_inspect_report.json` | rosbag-backed per-bag topic/duration inspection. | Any bag work. | **Current** for `newbags_2021`. |
| `~/catkin_ws/src/4WD_description/src/camera/PROJECT_HANDOFF.md` | 2026-03-29 Phase 2 handoff. | Legacy/paper narrative. | Superseded for Phase 3; still canonical for Phase 2. |
| `docs/PROXY_LABEL_RECALIBRATION_STUDY.md` | v2 rule semantics vs human review; graded v3 direction; sequencing after audit/crosswalk. | Before authoring `label_spec_reliability_v3.yaml`. | **Current.** |
| `docs/CROSS_MODAL_CONSISTENCY_LITERATURE_AND_AUDIT_PLAN.md` | Literature map + audit plan; pointers to `cross_modal_audit/` and `v2_human_cross_modal_crosswalk/`. | Before v3 label spec; interpret audit tables. | **Current.** |
| `docs/PHASE3_CURRENT_HANDOFF_SYNC.md` | Short pointer to project-control + key evidence docs for the next agent. | First file in a new session (optional). | **Current.** |
| `docs/EVAL_PROTOCOL.md`, `docs/PROPOSAL_CLEANUP.md` | Characterize vs light protocol; cleanup rationale and evidence. | Eval or cleanup changes. | **Current** — standalone docs now exist (replaces older “not found” note). |

---

## 6. Data and bag inventory

### 6.1 Bag corpus

| Location | Count | Role |
|---|---|---|
| `~/bags/usv/newbags_2021/` | **6** | Canonical benchmark: `dusk_barge.bag`, `dusk_mooring.bag`, `dusk_party_glare.bag`, `move_pass_launch.bag`, `night_bridge.bag`, `night_tanker.bag`. |
| `~/bags/usv/newbags_2021/_excluded_no_center_cam/` | — | Excluded by project convention. |
| `~/bags/usv/{basin,ferry,sail,sunset_ride}.bag` | 4 | Additional USV bags. **Topic-unverified** in Phase 3 context. Deferred. |
| `~/bags/new_bags/out_uniform_batch/{0good,0bad,0maybe}/*.bag` | many | Robot / uniform-naming batch. **Topic-unverified.** Possible future stressed-condition corpus. Deferred. |

### 6.2 Bag replay assumptions

- **Image topic:** `/center_camera/image_color/compressed` (**confirmed** across the six `newbags_2021` bags; cited in `test/run_benchmark_full_cleanup_20260417/run_manifest.json` `image_topic`, `configs/benchmark.yaml`, and adjudication packet config).
- **Message type:** `sensor_msgs/CompressedImage` (**confirmed** by `reference_notes/OLD_WORKSPACE_INSPECTION.md` — original topic name also carries JPEG-compressed frames).
- Replay rate default `-r 0.5` in `scripts/run_phase3_bag_eval.sh`.
- Default warmup 120s (script default) / 180s (bundle script default); canonical night_bridge characterize reference used **360s** because the producer loads proposal/context weights on the first image; historical bundles used 300s. (See `test/run_night_bridge_characterize_reference_20260417/protocol_reference_notes.txt`.)

### 6.3 Extracted frames

- `data/frames/manifest.jsonl` — 240 rows (stride + per-bag cap from `configs/extraction.yaml`).
- `data/frames/{dusk_barge,dusk_mooring,dusk_party_glare,move_pass_launch,night_bridge,night_tanker}/*.png` — PNGs grouped per bag.
- Example row keys: `bag`, `bag_path`, `topic`, `seq_in_bag_extract`, `ros_time_sec`, `frame_path`.

### 6.4 Paired manifests and branch outputs

| Path | Purpose |
|---|---|
| `data/branch_outputs/proposal/grounding_dino/*.json` | Active per-frame `ProposalBranchOutput` JSON. |
| `data/branch_outputs/proposal/yolo11/*.json` | YOLO11 baseline proposal JSON (preserved). |
| `data/branch_outputs/context/mask2former_swin_tiny_ade/*.json` + `masks/*.png` | Active per-frame context JSON + binary water mask PNGs. |
| `data/branch_outputs/context/segformer_b0_ade/...` | SegFormer baseline. |
| `data/branch_outputs/context/legacy_waterseg/...` | legacy_waterseg baseline. |
| `data/paired/dino_mask2former/frame_paired_manifest.jsonl` | Active frame-level paired manifest. |
| `data/paired/dino_mask2former/proposal_paired_manifest.jsonl` | Active per-proposal paired manifest. |
| `data/paired/dino_mask2former/aligned/records/*.json` | Per-proposal `ProposalContextPair` JSON records (the fusion input). |
| `data/paired/dino_mask2former/aligned/context_patches/` | Optional expanded-ROI context patches. |
| `data/paired/baseline_yolo11/aligned/` | YOLO11 + legacy_waterseg baseline aligned records. |
| `data/paired/context_ablation_segformer/aligned/` | DINO + SegFormer ablation aligned records. |
| `data/paired/aligned/records/` and `context_patches/` | Earlier (pre-DINO-default) aligned records. Historical. |

### 6.5 Labels

`data/labels/`:
- `reliability_proxy_v1.jsonl` + `reliability_proxy_v1_report.json` — v1 proxy (historical).
- `reliability_proxy_v2.jsonl` + `reliability_proxy_v2_report.json` — v2 (historical; pre-DINO).
- `reliability_proxy_v2_grounding_dino.jsonl` + report — v2 under DINO + legacy_waterseg.
- **`reliability_proxy_v2_dino_mask2former.jsonl`** + report — **ACTIVE.**
- `reliability_proxy_v2_1_dino_mask2former.jsonl` + report — v2.1 ablation (kept, not default).
- `context_ablation/` — per-context-branch label variants used during the context ablation.

### 6.6 Per-run runtime output

- `outputs/ros_live_runtime/` — **live scratch area** for the running producer/reliability bridge (masks + aligned JSONs). The current convention is to **snapshot this into `test/run_*/raw/ros_live_runtime/`** at run end so evidence is isolated per run.

### 6.7 Benchmark / eval output folders (isolated per run)

All under `test/` — see §13.

---

## 7. Model / component inventory

### 7.1 Models and roles

| Component | Role | Status | Key files |
|---|---|---|---|
| **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`) | **Active proposal branch** | Primary | `paired/adapters/grounding_dino_hf.py`; config `configs/paired_stack.yaml` (`proposal_branch.impl: grounding_dino`). |
| **Mask2Former** (`facebook/mask2former-swin-tiny-ade-semantic`) | **Active context branch** (ADE semantic → binary water mask) | Primary | `paired/adapters/hf_ade_semantic_water_adapter.py`; config `configs/paired_stack.yaml`. |
| **YOLO11n** (`models/yolo_weights/yolo11n.pt`) | Proposal baseline | Preserved baseline | `models/yolo11/infer.py`; adapter `paired/adapters/yolo_ultralytics.py`; config `configs/paired_stack_yolo11_baseline.yaml`. |
| **YOLO26n** (`models/yolo_weights/yolo26n.pt`) | Proposal experimental track | Experimental (offline track only) | `models/yolo26/infer.py`. No paired-stack config; not promoted. |
| **legacy_waterseg** (LinkNet / SMP) | Context baseline | Preserved baseline | `paired/adapters/legacy_waterseg_adapter.py`; `models/legacy_waterseg/infer.py`; `configs/paired_stack_dino_legacy_waterseg_baseline.yaml`, `configs/context_ablation/paired_stack_waterseg.yaml`. Checkpoint source = `~/catkin_ws/src/4WD_description/src/camera/WaterSegNets/` (needs verification of exact path). |
| **SegFormer** (`b0_ade`) | Context baseline | Preserved baseline | `models/segformer/infer.py`; `configs/context_ablation/paired_stack_segformer.yaml`. |
| **Proposal cleanup** | Conservative same-class dedup of DINO proposals | **Active, default ON** | `paired/adapters/dino_proposal_cleanup.py`; knobs in `configs/paired_stack.yaml` under `proposal_branch.grounding_dino.proposal_cleanup`. |
| **Reliability head** | `ReliabilityFusionMLP` — 14-D in, sigmoid out | **Active** | `training/model.py`; `training/train_reliability.py`. |
| **Heteroscedastic IoU regression head** | `HeteroscedasticFusionMLP` — 7-D in, μ/σ² out | Auxiliary / pretext | `training/model.py`; `training/train_iou_baseline.py`; `configs/phase5_iou_baseline.yaml`; outputs `outputs/phase5_iou_baseline/run_20260415_203435/`. |
| **MC dropout** | Repeated stochastic forwards of reliability head → mean/variance of probability | **Active** (validation-time eval) | `training/mc_dropout.py`. |
| **Packaged operating point** | Pointer from `configs/active_reliability_operating_point.json` → PR-AUC checkpoint + calibrated threshold | **Active** | `training/reliability_operating_point.py` (`PackagedReliabilityRuntime`); `runtime/packaged_reliability_entry.py`. |
| **Probabilistic extension stub** | Hook surface for future uncertainty (proposal variance, class logits, fusion posterior) | Deferred (hooks only) | `paired/fusion/probabilistic.py`; `docs/PROBABILISTIC_EXTENSION.md`. |

### 7.2 Active training run

**`outputs/phase5_reliability/run_interactfeat_v20_20260416/`**

| File | Role |
|---|---|
| `checkpoint_best_pr_auc.pt` | **Active weights** (epoch 6, val PR-AUC 0.4808). |
| `checkpoint_best.pt` | Min-BCE checkpoint (epoch 60); **preserved as baseline only**, not active. |
| `summary.json` | n_train 2855, n_val 1601 (val bags: `night_tanker`, `move_pass_launch`), branch stack + label artifact echo, MC-dropout stats, both checkpoints' metrics. |
| `metrics.jsonl` | Per-epoch metrics. |
| `mc_dropout_val.jsonl` | MC-dropout per-epoch validation stats. |
| `operating_point.json` | Run-local copy of the packaged operating point (mirror of `configs/active_reliability_operating_point.json`). |
| `threshold_calibration_standalone.json` | Threshold sweep (3260 thresholds, `score_min` ≈ 0.378, `score_max` = 1.0, `score_median` ≈ 0.481). |

### 7.3 Complete `configs/` inventory

| Config | Role | Status |
|---|---|---|
| `paired_stack.yaml` | Active DINO + Mask2Former stack, cleanup ON. | **Active.** |
| `paired_stack_cleanup_ab_off.yaml` | Same as active but `proposal_cleanup.enabled: false`. | **Active A/B variant.** |
| `paired_stack_dino_legacy_waterseg_baseline.yaml` | DINO + legacy_waterseg stack. | Baseline. |
| `paired_stack_yolo11_baseline.yaml` | YOLO11 + legacy_waterseg stack. | Baseline. |
| `context_ablation/paired_stack_mask2former.yaml` | DINO + Mask2Former (same as active paths). | Reference. |
| `context_ablation/paired_stack_segformer.yaml` | DINO + SegFormer. | Ablation baseline. |
| `context_ablation/paired_stack_waterseg.yaml` | DINO + legacy_waterseg. | Ablation baseline. |
| `phase5_reliability_train.yaml` | Active Phase 5 reliability training config. | **Active.** |
| `phase5_reliability_train_v2_1_mask2former.yaml` | v2.1-label ablation. | Ablation. |
| `phase5_reliability_train_yolo11_baseline.yaml` | YOLO11 + legacy_waterseg reliability training. | Baseline. |
| `phase5_context_ablation_{mask2former,segformer,waterseg}.yaml` | Per-context-branch training configs. | Ablation. |
| `phase5_iou_baseline.yaml` | Heteroscedastic IoU regression (auxiliary). | Auxiliary. |
| `phase5_train.yaml` | Older training config. | Legacy within Phase 3. |
| `label_spec_reliability_v1.yaml` | v1 label spec. | Historical. |
| `label_spec_reliability_v2.yaml` | **v2 label spec.** | **Active.** |
| `label_spec_reliability_v2_1_mask2former.yaml` | v2.1 label spec. | Ablation. |
| `extraction.yaml` | Frame extraction controls (stride, caps, bags). | Current. |
| `benchmark.yaml` | Shared per-track benchmark defaults (weights, device). | Current. |
| `active_reliability_operating_point.json` | Packaged runtime pointer (PR-AUC checkpoint + threshold ≈ 0.8823). | **Active.** |

---

## 8. Paired scaffold inventory (`paired/`)

| Path | Role | Status |
|---|---|---|
| `paired/schemas/proposal.py` + `paired/schemas/json/proposal_branch_output.schema.json` | `ProposalBranchOutput` / `ProposalRecord` / `BBox` + JSON schema. | Active. |
| `paired/schemas/context.py` + `paired/schemas/json/context_branch_output.schema.json` | `ContextBranchOutput` + JSON schema. | Active. |
| `paired/schemas/fusion.py` + `paired/schemas/json/fusion_input.schema.json` | `ProposalContextPair` + JSON schema. | Active. |
| `paired/adapters/proposal_base.py` | `ProposalBranchAdapter` interface. | Active. |
| `paired/adapters/context_base.py` | `ContextBranchAdapter` interface. | Active. |
| `paired/adapters/proposal_factory.py` | Selects adapter from `proposal_branch.impl`. | Active. |
| `paired/adapters/context_factory.py` | Selects adapter from `context_branch.impl`. | Active. |
| `paired/adapters/grounding_dino_hf.py` | **Active** DINO proposal adapter; integrates `dino_proposal_cleanup`. | Active. |
| `paired/adapters/dino_proposal_cleanup.py` | **Active** conservative same-class dedup. `DinoProposalCleanupConfig` + `apply_dino_proposal_cleanup`. | Active. |
| `paired/adapters/yolo_ultralytics.py` | YOLO11/YOLO26 proposal adapter. | Baseline. |
| `paired/adapters/hf_ade_semantic_water_adapter.py` | **Active** Mask2Former (and SegFormer) ADE semantic → binary water mask adapter. | Active. |
| `paired/adapters/legacy_waterseg_adapter.py` | LinkNet legacy_waterseg adapter. | Baseline. |
| `paired/alignment/proposal_context.py` | Per-proposal alignment: water overlap, expanded ROI, shoreline-distance proxy, `feature_dict`. | Active. |
| `paired/pipelines/export_branch_outputs.py` | Writes `data/branch_outputs/...` JSON/masks. | Active. |
| `paired/pipelines/build_paired_manifests.py` | Builds `frame_paired_manifest.jsonl` + `proposal_paired_manifest.jsonl`. | Active. |
| `paired/pipelines/promote_grounding_dino_proposals.py` | Snapshot / promote DINO proposal tree. | Active helper. |
| `paired/fusion/fusion_head.py` | `pair_to_feature_vector` (handcrafted 14-D with 3 interaction terms) + placeholder MLP. | **Active** feature construction (the 14-D used by the reliability head). |
| `paired/fusion/probabilistic.py` | `ProbabilisticExtensionStub`, `NotImplementedProbabilistic`, `register_uncertainty_hooks`. | Hooks only. |

---

## 9. Phase 5 training / reliability inventory

### 9.1 Code

| Path | Role |
|---|---|
| `training/labels/generate_reliability_labels.py` | Only supported label generator (consumes `label_spec_reliability_v*.yaml`). |
| `training/features.py` | `pair_to_handcrafted_fusion_vector` (wrapper over fusion-head vector). |
| `training/dataset.py` | `PairedFusionDataset` (IoU-regression base). |
| `training/dataset_reliability.py` | `PairedReliabilityDataset` (reliability primary). |
| `training/model.py` | `ReliabilityFusionMLP`, `HeteroscedasticFusionMLP`. |
| `training/train_reliability.py` | Primary trainer (reliability + MC dropout). |
| `training/train_iou_baseline.py` | Auxiliary IoU-regression trainer. |
| `training/train.py` | Task-dispatching trainer (`--task reliability|iou_baseline`). |
| `training/mc_dropout.py` | Stochastic forwards → mean/variance of sigmoid output. |
| `training/eval_reliability_operating_point.py` | Eval packaged operating point. |
| `training/reliability_operating_point.py` | `PackagedReliabilityRuntime`. |
| `training/score_reliability_manifest.py` | Batch scoring over a manifest. |
| `training/common.py`, `training/config_utils.py` | Shared utilities. |

### 9.2 Active artifacts

- **Active checkpoint:** `outputs/phase5_reliability/run_interactfeat_v20_20260416/checkpoint_best_pr_auc.pt` (PR-AUC 0.4808, epoch 6).
- **Active threshold:** **0.8823032379150391** (`max_min_precision_recall`).
- **Packaged pointer:** `configs/active_reliability_operating_point.json`.
- **At active threshold:** precision 0.422, recall 0.458, F1 0.439, accuracy 0.957 on 1601 val events (59 pos / 1542 neg).

### 9.3 Preserved non-active training runs

- `outputs/phase5_reliability/` earlier runs: `run_20260415_203426`, `run_20260415_204745`, `run_20260415_205152`, `run_20260416_002220`, `run_20260416_004718`, `run_20260416_005105`. **Baseline only.** Use of `checkpoint_best.pt` / t=0.5 for any of these is considered obsolete at runtime.
- `outputs/phase5_reliability_v2_1_mask2former/run_interactfeat_v21_20260416/` + older runs — v2.1 ablation.
- `outputs/phase5_reliability_yolo11_baseline/run_20260416_002312/` — YOLO11 reliability baseline.
- `outputs/phase5_context_ablation/{mask2former,segformer,waterseg}/run_20260416_*` — context ablation.
- `outputs/phase5_iou_baseline/run_20260415_203435/` — auxiliary IoU baseline.

### 9.4 Offline-track output (not paired)

- `outputs/{legacy_waterseg,segformer,mask2former,yolo11,yolo26}/overlays/` — single-track offline overlays from `models/<track>/infer.py`.
- `outputs/ros_live_runtime/` — live scratch; snapshotted per-run into `test/run_*/raw/ros_live_runtime/`.

---

## 10. Detector / proposal branch history

1. **YOLO11 baseline** (starting point). Phase 3 paired outputs under `data/branch_outputs/proposal/yolo11/` and `data/paired/baseline_yolo11/aligned/`.
2. **Detector bottleneck hypothesis** → `experiments/detector_coverage_diagnostic/` (config + runner + outputs). Report: `experiments/detector_coverage_diagnostic/outputs/report/yolo11_vs_grounding_dino_comparison.json`, `comparison_tables.md`. Finding: ~48% of 240 frames had zero YOLO11 detections; DINO proposed ≥1 box on 240/240. See `docs/DECISION_SUMMARY_DETECTOR_BOTTLENECK.md`.
3. **Manual detector comparison** → `experiments/manual_eval_detector_quality/`. Subset manifest: 36 samples (reproducible seed + per-category cap). Labels: 36 rows in `output/labels/manual_scores.jsonl` (**complete**). Score: 30 DINO / 5 YOLO / 1 both / 0 neither. See `docs/DECISION_PRIMARY_PROPOSAL_GROUNDING_DINO.md`.
4. **Grounding DINO became active** → `configs/paired_stack.yaml` set `proposal_branch.impl: grounding_dino`; `data/branch_outputs/proposal/grounding_dino/` + `data/paired/dino_mask2former/` populated.
5. **DINO verbosity issue** surfaced during the manual adjudication packet review (`sheets/adjudication_label_sheet.csv` reviewer notes: "nested boxes on the same thing", "nested boxes on each other especially for the skyscraper"). The detections were usually **meaningful**; the problem was **nested/duplicate same-class boxes**, not hallucinated content.
6. **Proposal cleanup implemented** inside the real proposal path (`paired/adapters/dino_proposal_cleanup.py`, applied inside `GroundingDinoHFAdapter`, not a post-hoc filter). Class-aware, score-ordered greedy suppression. Default knobs: `require_same_class=true`, `contain_min_ratio=0.92`, `duplicate_iou_min=0.65`, `contain_min_area_px=400`.

---

## 11. Context branch history

1. **legacy_waterseg** (LinkNet) — initial Phase 3 context baseline. Mask2Former / SegFormer branch JSON + masks still produced today.
2. **Context ablation** under fixed DINO proposals → `outputs/phase5_context_ablation/{mask2former,segformer,waterseg}/run_20260416_*/`.
3. **Mask2Former promotion** — highest PR-AUC, non-trivial precision/recall at 0.5, meaningful MC variance. Now the active context branch. `configs/paired_stack.yaml` → `context_branch.impl: mask2former_swin_tiny_ade`. See `docs/DECISION_DEFAULT_CONTEXT_MASK2FORMER.md`.
4. **SegFormer** and **legacy_waterseg** preserved as baselines (adapters, configs, branch outputs, label reports all retained).
5. Per the decision doc, the **next related decision** (not yet executed) is **label-spec recalibration** under DINO + Mask2Former geometry (R2 / R7 thresholds). v2.1 tested, not promoted; v2.0 remains active.

---

## 12. Proposal cleanup inventory

### 12.1 Implementation

- `paired/adapters/dino_proposal_cleanup.py` — `DinoProposalCleanupConfig.from_mapping()` + `apply_dino_proposal_cleanup(proposals, cfg) -> (kept, stats)`.
- Applied **inside** `GroundingDinoHFAdapter.predict_frame` so all consumers (offline export, live producer, adjudication packet re-inference) share one proposal field.

### 12.2 Config knobs (in `configs/paired_stack.yaml`)

```
proposal_cleanup:
  enabled: true
  require_same_class: true
  contain_min_ratio: 0.92
  duplicate_iou_min: 0.65
  contain_min_area_px: 400.0
```

Cleanup-OFF A/B config: `configs/paired_stack_cleanup_ab_off.yaml` (identical except `enabled: false`).

### 12.3 Evidence supporting "cleanup ON"

- **Small A/B slice** (dusk_mooring + night_bridge, before/after): `test/run_cleanup_ab_night_bridge_20260416/` with `visuals/`, and the slice-level summary for the 1Hz night_bridge run in `test/run_night_bridge_eval_maxrate1hz_20260417/slice_metrics.json` → `dino_cleanup_from_aligned_pair_meta`: `mean_n_raw` 9.45, `mean_n_kept` 7.55, `mean_n_suppressed` 1.90 across 69 events (`total_suppressed` = 131).
- **Full six-bag rerun** with cleanup ON: `test/run_benchmark_full_cleanup_20260417/` — summary in `summaries/aggregate_summary.json` (87 events, packaged fraction reliable 0.184; characterization fraction 0.414) vs baseline `test/run_benchmark_full_20260416/summaries/aggregate_summary.json` (90 events, packaged fraction 0.178; characterization 0.456). Comparison in `test/run_benchmark_full_cleanup_20260417/comparison_vs_benchmark_full_20260416/comparison_summary.json`.
- **Per-event cleanup stats appear in aligned JSON / pair_meta** — the slice summary confirms `dino_cleanup_from_aligned_pair_meta` is populated per aligned record (field `pair_meta.dino_cleanup.{n_raw,n_kept,n_suppressed}` or equivalent).

### 12.4 Caveats

- Cleanup **reduces** proposal count; fewer scored events per bag. Night_bridge sparse protocol (0.2 Hz) is already noisy and cleanup amplifies that → motivated the protocol standardization in §14.
- Cleanup is **class-aware**; cross-class duplication (e.g. "ship" + "tugboat" on the same hull) is **not** suppressed.
- Absolute metric shifts are modest on the six-bag benchmark — cleanup is a **conservative** intervention, not a regularizer.

### 12.5 Packet visuals correction

The manual adjudication packet was regenerated to show **full DINO proposal fields** (`visuals/<id>/full_dino_overlay.png` + `full_dino_plus_mask_overlay.png` + `selected_vs_full_side_by_side.png`), not just the `selected_scored_panel.png` that feeds the reliability head. This change is what surfaced the nested-box issue and motivated cleanup.

---

## 13. Bag evaluation and run-bundle system

### 13.1 Launch files (in `~/catkin_ws/src/4WD_description/launch/`)

| Launch | Role |
|---|---|
| `camera_phase3_live_e2e.launch` | Live E2E (live camera input). |
| `camera_phase3_bag_e2e.launch` | Bag-replay E2E (producer + reliability node). |
| `camera_phase3_bag_eval_session.launch` | Bag E2E + collector. Default `max_rate_hz=0.2`; invoked by `scripts/run_phase3_bag_eval.sh`. |
| `camera_phase3_reliability.launch` | Reliability node only. |
| `camera_phase3_reliability_smoke.launch` | Smoke test. |

### 13.2 ROS nodes (in `~/catkin_ws/src/4WD_description/nodes/`)

| Node | Role |
|---|---|
| `camera_phase3_live_aligned_producer_node.py` | Subscribes to the image topic, runs the paired stack, publishes aligned records + masks, writes scratch to `outputs/ros_live_runtime/`. |
| `camera_phase3_reliability_node.py` | Consumes aligned records → `PackagedReliabilityRuntime` → publishes probability + thresholded decision. |
| `camera_phase3_bag_eval_collector_node.py` | Writes `events.jsonl` + `events.csv` for a bag-eval session. |
| `camera_phase3_aligned_path_replay_node.py` | Replays pre-recorded aligned records for offline eval. |

### 13.3 Scripts

| Script | Role |
|---|---|
| `scripts/run_phase3_bag_eval.sh` | Multi-bag (or single-bag) driver. Supports `--protocol {characterize,light}` (defaults to characterize / 1.0 Hz) and `--max-rate-hz`. Writes under `--out DIR`. |
| `scripts/run_phase3_benchmark_bundle.sh` | Full evidence-bundle orchestrator; allocates `test/run_NNN/` if `--run-dir` omitted; runs with `--protocol light` (0.2 Hz). |
| `scripts/summarize_phase3_bag_eval.py` | Per-run summarizer → `summaries/per_bag_summary.json` + `aggregate_summary.json` (schema v2, dual-threshold). |
| `scripts/package_phase3_evidence_bundle.py` | Builds the run manifest + copies config snapshots / env info. |
| `scripts/compare_phase3_benchmark_cleanup.py` | Diff two benchmark runs → `comparison_vs_<baseline>/comparison_summary.json` + `comparison_plots/`. |
| `scripts/summarize_cleanup_ab_slice.py` | Slice-level cleanup summary → `slice_metrics.json`. |
| `scripts/threshold_sensitivity_from_events.py` | Per-bag + aggregate threshold sweep over `events.jsonl`. |
| `scripts/build_manual_adjudication_packet.py` | Builds `manual_adjudication_packet/` from an eval run. |
| `scripts/build_midband_review.py`, `scripts/build_midband_stratified_review.py` | Midband review utilities. |
| `scripts/run_manual_adjudication_review.py` | Reviewer UI over the adjudication packet. |
| `scripts/regenerate_active_stack_grounding_dino.sh` | Regenerate branch outputs and manifests under the active stack. |
| `scripts/snapshot_yolo11_paired_tree.sh` | Snapshot the YOLO11 baseline paired tree. |
| `scripts/inspect_bags.py`, `scripts/extract_frames.py`, `scripts/verify_outputs.py`, `scripts/rosbag_play_center_camera.sh`, `scripts/run_all_tracks.sh`, `scripts/run_paired_pipeline.sh` | Data / offline-track utilities. |

### 13.4 Run folder structure

Typical evidence bundle (e.g. `test/run_benchmark_full_cleanup_20260417/`):

```
run_manifest.json              # schema phase3_evidence_bundle_v1
command_log.txt                # exact invocation
RECOVERY_NOTES.txt             # ad-hoc notes (if any)
config_snapshot/               # paired_stack / active_operating_point copies
env/                           # pip freeze / ros env snapshot
raw/
  events.jsonl                 # per-event JSONL (or per-bag rolled up)
  events.csv
  per_bag_summary.json
  ros_live_runtime/            # isolated snapshot of the live scratch area
summaries/
  per_bag_summary.json
  aggregate_summary.json       # schema phase3_aggregate_summary_v2
  notes.txt
overlays/
  <bag_id>/*.png               # selected scored panels (see overlays/README.txt)
plots/
  aggregate_bag_comparison.png
  aggregate_fraction_reliable.png
  dual_threshold_aggregate_table.json
  dual_threshold_fraction_by_bag.png
  per_bag_event_interval_<bag>.png
  per_bag_prob_hist_<bag>.png
  per_bag_prob_timeseries_<bag>.png
aligned_samples/<bag_id>/      # representative aligned JSONs
comparison_vs_<baseline_run>/  # (cleanup run only) cleanup diff
  comparison_summary.json
  comparison_plots/
threshold_sensitivity/         # (benchmark_full only)
  threshold_sweep_aggregate.json
  threshold_sweep_per_bag.json
  threshold_heatmap_bags_vs_tau.png
  per_bag_threshold_curve_<bag>.png
  aggregate_threshold_curve.png
manual_adjudication_packet/    # (benchmark_full only; see §15)
midband_review/, midband_stratified_review/
```

### 13.5 Per-run isolation

`outputs/ros_live_runtime/` is a **live scratch directory**; each eval run copies/moves it into `test/run_*/raw/ros_live_runtime/` so runs do not clobber each other. Confirmed by presence of `raw/ros_live_runtime/` inside `test/run_benchmark_full_cleanup_20260417/` and per-repeat directories inside `test/run_night_bridge_cleanup_variance_20260417/repeat_{01,02,03}/ros_live_runtime/`.

---

## 14. Eval protocol standardization

Two protocols are defined in `scripts/run_phase3_bag_eval.sh` and reflected in launch arguments:

| Protocol | Purpose | max_rate_hz | Scripts |
|---|---|---|---|
| **characterize** | Denser single-bag sampling for focused studies. Current default for `run_phase3_bag_eval.sh`. | **1.0** | `scripts/run_phase3_bag_eval.sh` (default). |
| **light** | Sparse multi-bag long-session sampling; matches historical evidence bundles. | **0.2** | `scripts/run_phase3_benchmark_bundle.sh` (hardcoded); `scripts/run_phase3_bag_eval.sh --protocol light`. |

`--max-rate-hz X` overrides `--protocol` when set. Launch file defaults remain `max_rate_hz=0.2` in `camera_phase3_bag_eval_session.launch`; the script passes the protocol-derived value as an explicit arg, so changing the protocol does **not** touch the live/bag E2E launch defaults.

### 14.1 Known caveat — wall-clock gating

`run_phase3_bag_eval.sh` polls `launch.log` for `[phase3_live] models ready` before starting `rosbag play`, but the producer only loads proposal/context weights on the **first image**. The ready line therefore usually appears **only after replay starts**, producing a pre-bag warning even on valid runs. Rule: trust `launch.log` content and event counts, not the pre-bag poll.

### 14.2 Night_bridge stabilization evidence

- **Sparse protocol (0.2 Hz)** repeats: `test/run_night_bridge_cleanup_variance_20260417/repeat_{01,02,03}/` — n_scored_events 10–13; `mean_prob_reliable` 0.193–0.507; `packaged_n_reliable` 1–3. **Noisy.**
- **1.0 Hz "characterize" intervention**: `test/run_night_bridge_eval_maxrate1hz_20260417/stabilization_summary.json` — 69 scored events, `mean_prob_reliable` 0.488, `packaged_n_reliable` 21 (`packaged_fraction_reliable` 0.304), `mean_n_suppressed` 1.90 across all 69 (cleanup active).
- **Canonical reference**: `test/run_night_bridge_characterize_reference_20260417/` — same protocol, 360s warmup, used as diff base for future night_bridge-specific studies (no summaries folder yet at this path; metrics live in `raw/`).

### 14.3 No standalone protocol doc yet

The rules are encoded in (a) `scripts/run_phase3_bag_eval.sh` header, (b) `test/run_night_bridge_eval_maxrate1hz_20260417/protocol_eval_notes.txt`, (c) `test/run_night_bridge_characterize_reference_20260417/protocol_reference_notes.txt`, and (d) `test/run_benchmark_full_cleanup_20260417/summaries/notes.txt`. **A dedicated `docs/EVAL_PROTOCOL.md` would be a good artifact to create during the Cursor setup pass** — currently not found.

---

## 15. Manual adjudication / labeling artifacts

### 15.1 Original detector manual-eval tool

- `experiments/manual_eval_detector_quality/` — keyboard-driven scoring of 36 stratified samples.
- `output/subset_manifest.json` — 36 samples (schema incl. `seed`, `per_category_target`, `category_counts_in_subset`).
- `output/labels/manual_scores.jsonl` + `.csv` — **36 rows, complete.**
- Result: DINO 30 / YOLO 5 / both 1 / neither 0. Drove the DINO promotion.

### 15.2 15-event adjudication packet (post-DINO)

Location: `test/run_benchmark_full_20260416/manual_adjudication_packet/`

| Subfolder | Contents |
|---|---|
| `selected_events/` | `adjudication_candidates.csv`, `adjudication_candidates.json`, `adjudication_visual_report.json`. |
| `json/` | Per-event aligned record JSON. |
| `visuals/<id>/` | `selected_scored_panel.png`, `full_dino_overlay.png`, `full_dino_plus_mask_overlay.png`, `selected_vs_full_side_by_side.png` (full-DINO overlays = the correction). |
| `sheets/adjudication_label_sheet.csv` | **Reviewer sheet, 15 events + header** — partially filled (e.g. NB_HI_01..03 have `ambiguous` labels + reviewer notes). |
| `sheets/adjudication_review_state.json` | Session state (resume-safe). |
| `notes/INSTRUCTIONS.md`, `notes/PANELS_README.txt` | Reviewer instructions. |

Candidate IDs present: `DM_HI_01`, `DPG_HI_01`, `MPL_LO_01..03`, `NB_HI_01..07`, `NT_LO_01..03`.

### 15.3 Interactive review script

- `scripts/run_manual_adjudication_review.py` — reviewer UI over the packet above.

### 15.4 Key conclusion

Reviewers found DINO detections were usually **meaningful**; the main problem was **nested / duplicate same-class boxes** on the same object (e.g., buildings, ships). This motivated the proposal cleanup in §12.

---

## 16. Current roadmap / next actions

### 16.1 Immediate (already partially done)

- [x] Characterize vs light protocol split implemented in `scripts/run_phase3_bag_eval.sh`.
- [x] Canonical night_bridge characterize reference run captured (`test/run_night_bridge_characterize_reference_20260417/`).
- [x] Dense six-bag characterize reference (`test/run_characterize_sixbag_active_20260419/`) + `summary/CHARACTERIZE_SIXBAG_FINDINGS.md`.
- [x] Regime diagnosis (`test/run_characterize_sixbag_active_20260419/diagnostics/`).
- [x] Manual regime review packet + analysis (`manual_regime_review_packet/`, `scripts/build_manual_regime_review_packet.py`, `scripts/run_manual_regime_review.py`).
- [x] Proxy recalibration study (`docs/PROXY_LABEL_RECALIBRATION_STUDY.md`).
- [x] Cross-modal literature + audit (`docs/CROSS_MODAL_CONSISTENCY_LITERATURE_AND_AUDIT_PLAN.md`, `cross_modal_audit/`, `scripts/audit_cross_modal_consistency.py`).
- [x] v2–human–cross-modal crosswalk (`v2_human_cross_modal_crosswalk/`, `scripts/build_v2_human_cross_modal_crosswalk.py`).
- [x] Proposal cleanup implemented and validated on slice A/B + full six-bag.
- [x] Standalone `docs/EVAL_PROTOCOL.md` + `docs/PROPOSAL_CLEANUP.md`.
- [ ] Refresh `docs/PHASE_SCAFFOLD_SUMMARY.md` "Active stack" line (currently still says DINO + legacy_waterseg) — optional doc hygiene.

### 16.2 Near-term

- [ ] **Draft** `configs/label_spec_reliability_v3.yaml` (**spec only**). **Do not** generate v3 JSONL, retrain, or change τ until the spec is approved.
- Use `scripts/run_phase3_bag_eval.sh` (characterize / 1.0 Hz, cleanup ON) for any focused single-bag study; diff against `test/run_night_bridge_characterize_reference_20260417/` or the six-bag run as appropriate.
- Use `scripts/run_phase3_benchmark_bundle.sh` (light / 0.2 Hz, cleanup ON) only when a new comparable multi-bag bundle is genuinely needed.
- Do not tune cleanup knobs unless fresh evidence demands it.
- Do not change the packaged runtime threshold.
- Do not retrain.

### 16.3 Medium-term (deferred)

- After v3 spec approval: generate v3 labels to a **new** JSONL path only; train v3 in a **new** `outputs/` folder; calibrate operating point separately; compare v2 vs v3 on `test/run_characterize_sixbag_active_20260419/`.
- Evaluate additional USV bags after topic verification (§6.1 row 3 and §BAG_INVENTORY row 3).
- Extend uncertainty past MC dropout (proposal-regression variance, class-logit variance, fusion posterior — per `docs/PROBABILISTIC_EXTENSION.md`).
- Paper writeup: reuse `summaries/PHASE_5_STATUS.md` + decision docs + threshold-sensitivity evidence.

### 16.4 Do NOT yet

- Full paper reproduction (Feng 2020).
- Retrain or re-calibrate the operating point.
- Expand to all bags in `~/bags/`.
- Delete any legacy/baseline artifact.

---

## 17. Do-not-touch / caution areas

1. **Phase 2 code** at `~/catkin_ws/src/4WD_description/src/camera/` (nodes, lib, legacy, offline, plotting, WaterSegNets, PROJECT_HANDOFF.md) — read-only reference. Don't overwrite.
2. **Do not create a new restart folder.** All active work stays inside `camera_phase3_restart/`.
3. **Do not delete YOLO11/YOLO26/legacy_waterseg/SegFormer baselines** — they back ablation claims and may be re-exercised for the paper.
4. **Do not claim full paper reproduction.** Current alignment = structural only; uncertainty = MC-dropout on reliability head only.
5. **Do not change `configs/active_reliability_operating_point.json`** or the packaged threshold casually. Changing either invalidates published run bundles and the adjudication packet.
6. **Do not change cleanup knobs** in `configs/paired_stack.yaml` `proposal_cleanup` without a fresh A/B + full bundle diff.
7. **Do not retrain** unless evaluation protocol and label spec are explicitly bumped together.
8. **Do not confuse** `overlays/*.png` (selected scored panels the reliability head saw) with `manual_adjudication_packet/visuals/<id>/full_dino_*.png` (full DINO proposal field). The former is post-scoring; the latter is raw DINO.
9. **Do not expand bag scope** past `newbags_2021` without running the same topic/camera checks used for that corpus (`docs/BAG_INVENTORY.md`).
10. **Do not change eval protocol** (characterize vs light) without recording it in the run's `run_manifest.json` and a note alongside it.
11. **Do not silently fall back** to `checkpoint_best.pt` (min-BCE) or `t=0.5` at runtime. `runtime/packaged_reliability_entry.py` intentionally has no silent fallback; keep that invariant.
12. **Do not re-run detectors** (DINO or YOLO) inside adjudication packet regeneration without matching the live producer config — otherwise "full DINO overlay" won't match what the runtime actually saw.

---

## 18. Cursor optimization recommendations (for later, do not create yet)

### 18.1 Files that should be created next (Cursor-setup pass)

| Proposed file | What it should contain |
|---|---|
| `instructions.md` (or `AGENTS.md` at workspace root) | Short project pitch, the 12-point "do not touch" list from §17, current active stack values (DINO / Mask2Former / cleanup ON / PR-AUC / 0.8823), the protocol rule, and a pointer to **this** inventory as the source of truth. Tell agents: "read `PROJECT_INVENTORY_AND_STATE.md` first." |
| `roadmap.md` | §16 as a living checkbox list (immediate / near / medium / deferred). |
| `AGENT_HANDOFF.md` | §2 (current state summary) + §2.6 anti-assumption + §17 do-not-touch. Written specifically for ChatGPT handoff. |
| `PROJECT_STATE.md` | Single source of truth for **volatile** facts: active run_id, active checkpoint path, active threshold, active cleanup knobs, canonical characterize reference, last benchmark run. Update on every "active" change. |
| `docs/EVAL_PROTOCOL.md` | Consolidate the characterize-vs-light rules currently scattered in `scripts/run_phase3_bag_eval.sh` header + `test/*/protocol_*_notes.txt`. |
| `docs/PROPOSAL_CLEANUP.md` | Consolidate cleanup design, knobs, A/B evidence, caveats (pull from this report §12). |
| `.cursor/rules/*.mdc` | See §18.2. |
| `.cursorignore` | See §18.3. |

### 18.2 Suggested Cursor rules to design (do not create yet)

- **`project-facts.mdc` (always-on):** the volatile facts listed in `PROJECT_STATE.md` — active detector/context/checkpoint/threshold/cleanup settings, canonical bag list, image topic, current stopping point; plus the "no retrain / no threshold change / no cleanup tune / no full-bag rerun" rules.
- **`do-not-touch.mdc` (always-on):** §17 in condensed form.
- **`eval-protocol.mdc` (globs: `scripts/run_phase3_*.sh`, `launch/camera_phase3_*.launch`, `test/**/protocol_*`):** characterize=1.0 Hz / light=0.2 Hz / launch default 0.2 Hz / wall-clock gating caveat.
- **`paired-scaffold.mdc` (globs: `paired/**`):** schemas are stable; adapters are plug-ins via factories; `fusion_head.py` 14-D vector is the contract with training.
- **`runtime.mdc` (globs: `runtime/**`, `training/reliability_operating_point.py`):** no silent fallback to min-BCE / t=0.5; `PackagedReliabilityRuntime` is the only runtime entry.
- **`training.mdc` (globs: `training/**`, `configs/phase5_*.yaml`):** dual checkpointing, MC dropout, label-spec provenance, v2.0 is active.
- **`legacy-readonly.mdc` (globs: `~/catkin_ws/src/4WD_description/src/camera/**` excluding `camera_phase3_restart/**`):** read-only Phase 2.

### 18.3 Suggested `.cursorignore` (do not create yet)

High-size or repetitive folders that dilute context and should be summarized instead of indexed:

```
# Legacy bulk
~/catkin_ws/src/4WD_description/src/camera/WaterSegNets/dataset_reshaped_*/
~/catkin_ws/src/4WD_description/src/camera/WaterSegNets/mlmodel_files/
~/catkin_ws/src/4WD_description/src/camera/WaterSegNets/onnx_files/
~/catkin_ws/src/4WD_description/src/camera/plotting/plots_*/
~/catkin_ws/src/4WD_description/src/camera/outputs/csv/
~/catkin_ws/src/4WD_description/src/camera/outputs/multivariate_analysis/
~/catkin_ws/src/4WD_description/src/camera/outputs/mv_satellites/

# Phase 3 bulk
camera_phase3_restart/data/frames/*/*.png
camera_phase3_restart/data/paired/**/aligned/context_patches/
camera_phase3_restart/data/paired/**/aligned/records/
camera_phase3_restart/data/branch_outputs/**/masks/
camera_phase3_restart/outputs/*/overlays/
camera_phase3_restart/outputs/ros_live_runtime/
camera_phase3_restart/test/**/overlays/
camera_phase3_restart/test/**/aligned_samples/
camera_phase3_restart/test/**/raw/ros_live_runtime/
camera_phase3_restart/test/**/manual_adjudication_packet/visuals/
camera_phase3_restart/test/**/midband_review/panels/
camera_phase3_restart/test/**/midband_stratified_review/panels/
camera_phase3_restart/test/**/midband_stratified_review/plots/
camera_phase3_restart/test/**/plots/
camera_phase3_restart/test/**/comparison_*/comparison_plots/
**/__pycache__/
```

Summaries, manifests, operating-point JSON, and configs stay indexable.

### 18.4 Files agents should always read at task start

1. `camera_phase3_restart/PROJECT_INVENTORY_AND_STATE.md` (this file).
2. `camera_phase3_restart/configs/active_reliability_operating_point.json`.
3. `camera_phase3_restart/configs/paired_stack.yaml`.
4. `camera_phase3_restart/docs/ARCHITECTURE_SPEC.md`.
5. `camera_phase3_restart/docs/PHASE_5_PLAN.md`.
6. `camera_phase3_restart/docs/ACTIVE_RELIABILITY_OPERATING_POINT.md`.
7. (future) `PROJECT_STATE.md` and `docs/EVAL_PROTOCOL.md` once they exist.

### 18.5 Files agents should NOT pull into context unless needed

- Any `outputs/**/overlays/*.png`, `test/**/overlays/**`, `test/**/plots/**`, `test/**/manual_adjudication_packet/visuals/**` (binary / visual).
- `data/frames/**/*.png`, `data/paired/**/aligned/records/*.json`, `data/paired/**/aligned/context_patches/*` (bulk).
- Full `outputs/ros_live_runtime/`, per-run `raw/ros_live_runtime/`.
- Full per-run `events.jsonl` — the `per_bag_summary.json` / `aggregate_summary.json` is usually enough.
- `__pycache__/`, `.pt` checkpoints.

---

## 19. File index appendix (high-signal only)

### Root

- `camera_phase3_restart/README.md` — quick start.
- `camera_phase3_restart/PROJECT_PLAN.md` — Phase 3 scope / non-goals.
- `camera_phase3_restart/PROJECT_INVENTORY_AND_STATE.md` — **this document**.

### `configs/`

- `paired_stack.yaml` — **active** DINO + Mask2Former + cleanup ON.
- `paired_stack_cleanup_ab_off.yaml` — cleanup-OFF A/B.
- `paired_stack_dino_legacy_waterseg_baseline.yaml`, `paired_stack_yolo11_baseline.yaml`, `context_ablation/paired_stack_{mask2former,segformer,waterseg}.yaml` — preserved baselines / ablations.
- `phase5_reliability_train.yaml` — **active** training config.
- `phase5_reliability_train_v2_1_mask2former.yaml`, `phase5_reliability_train_yolo11_baseline.yaml`, `phase5_context_ablation_{mask2former,segformer,waterseg}.yaml`, `phase5_iou_baseline.yaml`, `phase5_train.yaml` — ablations/baselines.
- `label_spec_reliability_v1.yaml`, **`label_spec_reliability_v2.yaml`** (active), `label_spec_reliability_v2_1_mask2former.yaml`.
- `extraction.yaml`, `benchmark.yaml`.
- `active_reliability_operating_point.json` — **packaged pointer**.

### `paired/`

- `schemas/{proposal,context,fusion}.py` + `schemas/json/*.schema.json`.
- `adapters/{proposal_base,context_base,proposal_factory,context_factory}.py`.
- `adapters/grounding_dino_hf.py` + `adapters/dino_proposal_cleanup.py` (active proposal).
- `adapters/hf_ade_semantic_water_adapter.py` (active context; also handles SegFormer backend).
- `adapters/yolo_ultralytics.py`, `adapters/legacy_waterseg_adapter.py` (baselines).
- `alignment/proposal_context.py`.
- `fusion/fusion_head.py` (14-D `pair_to_feature_vector`), `fusion/probabilistic.py` (stub).
- `pipelines/export_branch_outputs.py`, `pipelines/build_paired_manifests.py`, `pipelines/promote_grounding_dino_proposals.py`.

### `training/`

- `train_reliability.py`, `train_iou_baseline.py`, `train.py`.
- `model.py` (`ReliabilityFusionMLP`, `HeteroscedasticFusionMLP`).
- `mc_dropout.py`, `dataset_reliability.py`, `dataset.py`, `features.py`.
- `eval_reliability_operating_point.py`, `reliability_operating_point.py`, `score_reliability_manifest.py`.
- `labels/generate_reliability_labels.py`.

### `runtime/`

- `packaged_reliability_entry.py` — single online entry.
- `score_aligned_record_cli.py` — batch-style CLI.

### `scripts/`

- `run_phase3_bag_eval.sh`, `run_phase3_benchmark_bundle.sh` — drivers.
- `summarize_phase3_bag_eval.py`, `package_phase3_evidence_bundle.py`.
- `compare_phase3_benchmark_cleanup.py`, `summarize_cleanup_ab_slice.py`, `threshold_sensitivity_from_events.py`.
- `build_manual_adjudication_packet.py`, `run_manual_adjudication_review.py`, `build_midband_review.py`, `build_midband_stratified_review.py`.
- `regenerate_active_stack_grounding_dino.sh`, `snapshot_yolo11_paired_tree.sh`.
- `inspect_bags.py`, `extract_frames.py`, `verify_outputs.py`, `rosbag_play_center_camera.sh`, `run_all_tracks.sh`, `run_paired_pipeline.sh`.

### `docs/`

- `ARCHITECTURE_SPEC.md`, `PHASE_5_PLAN.md`, `PROBABILISTIC_EXTENSION.md`.
- `ACTIVE_RELIABILITY_OPERATING_POINT.md`, `BAG_INVENTORY.md`.
- `DECISION_SUMMARY_DETECTOR_BOTTLENECK.md`, `DECISION_PRIMARY_PROPOSAL_GROUNDING_DINO.md`, `DECISION_DEFAULT_CONTEXT_MASK2FORMER.md`.
- `EXPERIMENT_DETECTOR_BOTTLENECK_PLAN.md`, `PHASE_SCAFFOLD_SUMMARY.md`.

### `data/`

- `frames/manifest.jsonl` + `frames/<bag_id>/*.png` (240 frames).
- `branch_outputs/proposal/{grounding_dino,yolo11}/*.json`.
- `branch_outputs/context/{mask2former_swin_tiny_ade,segformer_b0_ade,legacy_waterseg}/*.json` + `/masks/*.png`.
- `paired/dino_mask2former/{frame_paired_manifest.jsonl, proposal_paired_manifest.jsonl, aligned/records/*.json, aligned/context_patches/*}` — **active**.
- `paired/baseline_yolo11/aligned/` — YOLO baseline.
- `paired/context_ablation_segformer/aligned/` — SegFormer ablation.
- `paired/aligned/` — earlier (pre-DINO-default) aligned records (historical).
- `labels/reliability_proxy_v2_dino_mask2former.jsonl` (+ report) — **active**.
- `labels/reliability_proxy_v{1,2,2_1,2_grounding_dino}.jsonl` (+ reports) — historical / baselines.
- `labels/context_ablation/` — per-context-branch label variants.

### `outputs/`

- `phase5_reliability/run_interactfeat_v20_20260416/` — **active training run**.
- `phase5_reliability/run_20260415_*`, `run_20260416_00{2220,4718,5105}` — earlier non-interaction runs.
- `phase5_reliability_v2_1_mask2former/run_interactfeat_v21_20260416/` — v2.1 ablation.
- `phase5_reliability_yolo11_baseline/run_20260416_002312/`.
- `phase5_context_ablation/{mask2former,segformer,waterseg}/run_20260416_*/`.
- `phase5_iou_baseline/run_20260415_203435/`.
- `phase5/run_20260415_202846/` — earliest training sanity.
- `{legacy_waterseg,segformer,mask2former,yolo11,yolo26}/overlays/` — offline track overlays.
- `ros_live_runtime/` — live scratch (snapshotted per-run).
- `bag_eval/` — default bag-eval output root when `--out` is not given (mostly empty now).

### `test/` (evidence bundles)

- `run_benchmark_full_20260416/` — **baseline** six-bag bundle (no cleanup). Includes `threshold_sensitivity/` and `manual_adjudication_packet/`.
- `run_benchmark_full_cleanup_20260417/` — **cleanup-ON** six-bag bundle + `comparison_vs_benchmark_full_20260416/`.
- `run_cleanup_ab_night_bridge_20260416/` — slice A/B (dusk_mooring + night_bridge before/after).
- `run_night_bridge_cleanup_variance_20260417/{repeat_01..03}/` — sparse (0.2 Hz) repeatability.
- `run_night_bridge_eval_maxrate1hz_20260417/` — characterize (1.0 Hz) stabilization run + `stabilization_summary.json`, `slice_metrics.json`.
- `run_night_bridge_characterize_reference_20260417/` — canonical characterize reference for future diffs.

### `experiments/`

- `detector_coverage_diagnostic/{config.yaml, runner.py, outputs/{proposals_grounding_dino_supplement/, overlays_curated/, report/{comparison_tables.md, yolo11_vs_grounding_dino_comparison.json}}}`.
- `manual_eval_detector_quality/{config.yaml, stratify_subset.py, run_manual_eval.py, analyze_manual_labels.py, README.md, output/{subset_manifest.json, labels/manual_scores.{jsonl,csv}}}`.

### `summaries/`

- `PHASE_5_STATUS.md`, `STATUS_TABLE.md`, `BENCHMARK_REPORT.md`, `COMPARISON_TABLE.md`, `REPAIR_PASS_REPORT.md`, `track_{legacy_waterseg,yolo11,yolo26,segformer,mask2former}.md`.

### `reference_notes/`

- `OLD_WORKSPACE_INSPECTION.md`, `bag_inspect_report.json`.

### Launch + nodes (in `4WD_description/` root)

- `launch/camera_phase3_{live_e2e,bag_e2e,bag_eval_session,reliability,reliability_smoke}.launch`.
- `nodes/camera_phase3_{live_aligned_producer,reliability,bag_eval_collector,aligned_path_replay}_node.py`.

### Bags

- `~/bags/usv/newbags_2021/{dusk_barge,dusk_mooring,dusk_party_glare,move_pass_launch,night_bridge,night_tanker}.bag` (6 active).
- `~/bags/usv/_excluded_no_center_cam/` (excluded).
- `~/bags/usv/{basin,ferry,sail,sunset_ride}.bag` (topic-unverified, deferred).
- `~/bags/new_bags/out_uniform_batch/{0good,0bad,0maybe}/*.bag` (topic-unverified, deferred).

---

## Appendix A. Items marked "not found / needs verification"

- **Phase 2 `camera_phase2/` source** — only `__pycache__/` exists; true source location unclear.
- **legacy_waterseg checkpoint path** consumed by `paired/adapters/legacy_waterseg_adapter.py` — code path exists but the exact checkpoint file resolution was **not audited** in this inventory. Verify before re-exercising the legacy_waterseg context branch.
- **Standalone `docs/EVAL_PROTOCOL.md`** — not present; rules currently in script headers + run-folder notes.
- **Standalone `docs/PROPOSAL_CLEANUP.md`** — not present; rationale in config comments + adapter docstrings + §12 of this report.
- **`docs/PHASE_SCAFFOLD_SUMMARY.md` "Active stack" line** — still says `DINO + legacy_waterseg`; stale vs current `configs/paired_stack.yaml`.
- **`test/run_night_bridge_characterize_reference_20260417/summaries/`** — not present; metrics are in `raw/` (events + `per_bag_summary.json`). Intentional for a "reference" run, but worth noting when diffing.

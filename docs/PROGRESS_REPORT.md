================================================================================
PHASE 3 USV CAMERA RELIABILITY — PROJECT PROGRESS REPORT (FOR PRESENTATION)
================================================================================
Generated: 2026-04-21 (documentation snapshot; no training/eval runs executed)
Repository anchor: camera_phase3_restart/ (all paths below are relative unless noted)
================================================================================

1. Executive summary
--------------------------------------------------------------------------------
The project builds a ROS Noetic camera-side reliability / trust layer for an
Unmanned Surface Vehicle (USV): a learned reliability head scores paired
Grounding DINO proposals against Mask2Former water-context features so the
system can accept or reject detections for navigation/trust use.

Current active system status: proxy labels v2.0, PR-AUC-best v2 checkpoint,
packaged runtime threshold tau ≈ 0.8823 (max_min_precision_recall), proposal
cleanup ON, paired stack unchanged — v2 is the safe production-style baseline.

Current v3 status: v3 graded proxy labels exist; a first v3 model was trained
and evaluated offline and on inactive rosbag replays; v3 remains INACTIVE and
metrics-suspicious. Inactive six-bag evidence shows systemic over-permissiveness
(infrastructure/clutter accepted; watercraft under-scored).

Bottom line (one sentence): v2 remains active; v3 is inactive/quarantined; v3
appears over-permissive and needs targeted human review before fixes — not
calibration or activation.


2. Original paper alignment / research logic
--------------------------------------------------------------------------------
Original uncertainty-aware fusion paper logic (conceptual):
  - separate modality branches
  - regional / proposal fusion
  - uncertainty-aware reliability or trust decision
  - calibrated operating behavior

Maritime / USV camera analog in this codebase:
  - Grounding DINO = detector / proposal branch
  - Mask2Former = segmentation / context branch
  - proposal–context alignment = regional fusion analog
  - cross-modal consistency audit = detector/segmenter agreement and an
    uncertainty-style proxy (heuristic scores, not full Bayesian posteriors)
  - v3 graded labels = useful_clear / useful_degraded / ambiguous / not_useful
    as soft trust targets
  - reliability head = learned trust estimator from handcrafted features
  - inactive bag evaluation = runtime-style evidence before any promotion

Honesty: we are not fully reproducing the original paper; we implement a USV
camera-trust analog guided by its methodology (proxy labels, MC dropout on
the head only, bag-driven evaluation).


3. Active v2 baseline
--------------------------------------------------------------------------------
- Active labels: proxy v2.0 — data/labels/reliability_proxy_v2_dino_mask2former.jsonl
  (spec: configs/label_spec_reliability_v2.yaml).
- Active checkpoint: outputs/phase5_reliability/run_interactfeat_v20_20260416/
  checkpoint_best_pr_auc.pt (PR-AUC-best; epoch 6 in packaged operating point).
- Runtime threshold: ≈ 0.8823032379150391 (max_min_precision_recall), NOT 0.5,
  NOT min-BCE — configs/active_reliability_operating_point.json.
- Active operating point and paired stack: unchanged through the v3 work;
  configs/paired_stack.yaml (Grounding DINO + Mask2Former, cleanup ON).

Key artifact paths:
  - configs/active_reliability_operating_point.json — packaged v2 run, tau, paths
  - configs/paired_stack.yaml — active branch impl + cleanup knobs
  - data/labels/reliability_proxy_v2_dino_mask2former.jsonl — active training labels
  - outputs/phase5_reliability/run_interactfeat_v20_20260416/ — active v2 run
  - test/run_characterize_sixbag_active_20260419/ — canonical six-bag characterize
    reference (v2); test/run_benchmark_full_20260416/ and
    test/run_benchmark_full_cleanup_20260417/ — baseline bundles


4. Why v3 was created
--------------------------------------------------------------------------------
Evidence chain (summary):
  - Stratified manual regime review (~25 events) showed many model-low events
    were still human-useful for navigation context.
  - v2 proxy labels were hard binary and geometry-heavy; they did not encode
    useful_clear / useful_degraded / ambiguous / not_useful.
  - Cross-modal audit was added so label design is not “guessing” against the
    segmenter alone.
  - v2–human–cross-modal crosswalk quantified mismatch between human usefulness
    and v2’s packaged-negative behavior.

Important numeric facts (recorded crosswalk + review):
  - 25 reviewed events (manual regime review packet).
  - 23 human reliable_useful; 2 human ambiguous.
  - Among 23 human reliable_useful, v2 was positive on 5 rows and negative on
    18 rows on the joined offline rows (canonical crosswalk narrative).
  - Caveat: 24/25 joins are nearest-neighbor offline manifest matches, not
    exact live↔offline signal matches; interpret v2 rule columns as directional.


5. v3 label spec and enriched manifest
--------------------------------------------------------------------------------
v3 spec path: configs/label_spec_reliability_v3.yaml (draft_inactive; graded rules).

Target levels and scalar values:
  - useful_clear = 1.0
  - useful_degraded = 0.7
  - ambiguous = 0.4
  - not_useful = 0.0

Class groups / rule concepts (headline):
  - structure_over_water (e.g. bridge, pier bridge)
  - watercraft
  - thin_structure (rope, rigging, cable — low IoU expected)
  - shoreline_context (building, pier, dock)
  - human_or_dock_context (e.g. person near water)
  - generic_other (unknown classes map here)

Degraded scene logic: bag-name scene tiers (nominal vs degraded_night_or_glare)
drive R4/R7-style paths so night/glare reduces trust without forcing hard zero
when support exists.

Hard-negative logic: R1 low-score floor; R2 no water support restricted to
generic_other; R10/R11 safeguards; R12 default ambiguous (not silent hard-zero).

Cross-modal reserved fields: exported into the enriched manifest using the same
helpers as scripts/audit_cross_modal_consistency.py (consistency scores,
buckets, diagnostics, conflict flags, etc.).

Enriched manifest:
  - Path: data/paired/dino_mask2former/v3_label_inputs/proposal_paired_manifest_v3_enriched.jsonl
  - Row count: 4456 (matches original proposal_paired_manifest.jsonl)
  - Dry-run after enrichment: missing_field_tokens = {} (200-row dry-run and
    full generation both clean for required + reserved fields)

Caveats (manifest-time):
  - n_raw / n_kept / n_suppressed / suppression_ratio unavailable or null on
    aligned records (cleanup stats not on manifest).
  - proxy_semantics_gap_candidate is False everywhere at manifest time
    (runtime-only; needs prob_reliable).
  - Heuristic cross-modal fields are audit proxies, not full Bayesian
    uncertainty.


6. Manifest-level synthetic perturbation audit
--------------------------------------------------------------------------------
What it tested: eleven deterministic perturbations on enriched-manifest rows
(detector score scaling, IoU/water_frac scaling, frame water high/low,
forced cross-modal conflict, reserved degraded-scene flag, thin-structure IoU
zero, severe combo), re-running assign_proxy_label_v3 — feature/manifest-level,
not image pixels.

Why useful: validates monotonicity, hard-negative safeguards, and that single-
signal drops do not silently flip thin_structure or shoreline cases the wrong way.

Pass/fail narrative: 0 fragile cases, 0 suspicious cases; thin_structure rope
safeguard robust (203/204 R5 rows stayed useful_degraded under thin_structure
IoU-zero perturbation). force_useful_degraded_scene produced 0 target changes
(field reserved; no rule consumes it yet — documented as non-blocking).

Readiness recorded: synthetic_audit_supports_v3_label_generation.

REMINDER — real-world perturbation script: the user maintains a separate premade
real-world / image-level perturbation Python script. It was NOT used for this
manifest-level audit. Inventory it for later realistic image/bag robustness
testing after a corrected v3 model, calibration, and bag evaluation exist.
The manifest-level audit does not replace image-level robustness testing.


7. v3 label generation and distribution review
--------------------------------------------------------------------------------
v3 label artifact: data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1.jsonl
  - Row count: 4456
  - Target distribution (counts / shares): useful_degraded 1813 (~40.7%),
    ambiguous 1320 (~29.6%), not_useful 1155 (~25.9%), useful_clear 168 (~3.8%)
  - Machine report / human summary:
    data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1_report.json
    data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1_summary.md

Distribution review: data/labels/v3_distribution_review/V3_DISTRIBUTION_REVIEW_FINDINGS.md
  - Manual review cross-check: 25/25 joined; 23/23 human reliable_useful →
    useful_clear or useful_degraded (none to ambiguous/not_useful); both human
    ambiguous → useful_degraded; v3 recovers 18/23 human-useful rows that were
    v2-negative on the joined rows.
  - R2 hard-negative audit: 1153 rows; 100% generic_other; water-support
    invariants hold (documented in findings).
  - R12 ambiguous audit: 1316 rows (~29.6%); dominated by detections below
    per-class score floors — “better ambiguous than silent hard-negative” by design.
  - Training-readiness: 11/11 checks PASS before first v3 training.


8. Trainer soft-label support
--------------------------------------------------------------------------------
Original blocker: trainer/dataset expected y_reliable; v3 rows carry
target_level / target_value / sample_weight only — preflight crashed with
KeyError: 'y_reliable'.

What changed: soft-label support in training/dataset_reliability.py and
training/train_reliability.py — v3 target_value drives weighted BCE; v2
byte-compatible via y_reliable fallback. Classification metrics and threshold
calibration use derived binary y_ref = (target_value >= 0.5), which is identity
on v2 {0,1} and maps useful_clear ∪ useful_degraded → positive on v3.

Validation / review artifacts: outputs/phase5_reliability/v3_soft_label_support_review/
  (SOFT_LABEL_SUPPORT_FINDINGS.md, soft_label_support_summary.json, validator
  and one-batch smoke outputs).

No training was part of the support-only step beyond smoke/validator runs.


9. First v3 training run
--------------------------------------------------------------------------------
Run folder: outputs/phase5_reliability/run_v3_enriched_v1_20260420/

Label file: data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1.jsonl
Config: configs/phase5_reliability_train_v3_enriched_v1.yaml
Spec snapshot: configs/label_spec_reliability_v3.yaml

Target handling: soft BCE on target_value; derived-binary metrics at >= 0.5.

Best checkpoint by PR-AUC: checkpoint_best_pr_auc.pt (epoch 3, val PR-AUC ≈ 0.6206).
At t=0.5 on derived-binary (summary.json): accuracy ~0.583, precision ~0.542,
recall ~0.949, F1 ~0.690; val soft MAE ~0.343, MSE ~0.188 (see summary.json).

Best-BCE checkpoint issue: checkpoint_best.pt — degenerate all-negative-style
collapse (scores ~0.4613; P=R=F1=0 at 0.5 on val); do not use for evaluation.

State clearly: a v3 model artifact exists but v3 remains INACTIVE and not for
runtime replacement of v2.


10. Offline evaluation and calibration-prep
--------------------------------------------------------------------------------
Folder: outputs/phase5_reliability/run_v3_enriched_v1_20260420/offline_evaluation_calibration_prep/
Script: scripts/eval_v3_checkpoint_offline.py

Selected checkpoint: checkpoint_best_pr_auc.pt
Excluded: checkpoint_best.pt (degenerate min-BCE behavior)

Suspicious findings (validation split, derived-binary):
  - not_useful rows score too high vs useful_degraded (e.g. mean predicted prob
    ~0.765 vs ~0.806; ~97.8% of not_useful predicted positive at t=0.5).
  - generic_other: derived positive rate 0% but mean score ~0.664 (misalignment).
  - High acceptance rate at moderate thresholds (see threshold_sweep tables).
  - Calibration / reliability bins: top bin 0.9–1.0 shows lower positive rate
    than 0.8–0.9 (non-monotonic high-end behavior).

Readiness: v3_checkpoint_metrics_suspicious — do not treat val PR-AUC alone as
“beats v2” (different label positivity rates: v2 val ~59 pos / 1542 neg strict
binary vs v3 val 782 pos / 819 neg under derived-binary).

No active threshold update; no operating-point promotion; packaged v2 tau
unchanged.


11. Inactive v3 package
--------------------------------------------------------------------------------
Package folder:
  outputs/phase5_reliability/run_v3_enriched_v1_20260420/inactive_v3_eval_package/

Key files:
  - INACTIVE_V3_EVAL_PACKAGE_README.md
  - inactive_v3_eval_config.yaml — inactive eval wiring (checkpoint, labels, spec)
  - inactive_v3_operating_point_candidates.json — offline-only candidates,
    active:false, not_for_activation:true
  - inactive_v3_operating_point_RUNTIME_SCHEMA.json — shim passed to inactive
    bag-eval launch (active:false)

Characterization threshold for inactive bag runs: 0.825 (max_min_precision_recall
offline candidate on v3 validation) — WARNING: this is NOT runtime tau (~0.8823).

Status: active=false; package_type inactive_v3_eval_only; do not copy into
configs/active_reliability_operating_point.json.

Checkpoints: selected checkpoint_best_pr_auc.pt; excluded checkpoint_best.pt.


12. Inactive one-bag v3 evaluation
--------------------------------------------------------------------------------
Run folder: test/run_v3_inactive_onebag_move_pass_launch_20260420/

Bag: move_pass_launch (newbags_2021 corpus)
Threshold: 0.825 characterization only (NOT runtime tau)

Findings (94 v3-scored events):
  - Plumbing: inactive shim + launch path successfully scored v3 through the
    existing bag-eval collector pipeline (with documented collector caveat on
    decision_threshold/run_id fields echoing active v2 JSON).
  - Distribution: mean prob ~0.826, median ~0.864; 57.4% accepted at 0.825.
  - Compared to v2 characterize reference for the same bag: v3 far more
    accepting than v2 at packaged tau.
  - Class-level: antenna crane and crane show 100% acceptance at >=0.825;
    buildings mostly below gate — matches offline “infrastructure over-score”
    signature on bag evidence.

Readiness: plumbing passed; did NOT prove v3 is good for navigation trust.


13. Inactive six-bag v3 benchmark
--------------------------------------------------------------------------------
Run folder: test/run_v3_inactive_sixbag_benchmark_20260420/

Six bags: dusk_barge, dusk_mooring, dusk_party_glare, move_pass_launch,
night_bridge, night_tanker

Protocol: characterize (max_rate_hz 1.0, rate 0.5, duration 60 s, warmup 360 s)
for like-for-like comparison to test/run_characterize_sixbag_active_20260419/

Threshold: 0.825 characterization only (offline max_min(P,R) candidate)

Key result label: inactive_v3_sixbag_confirms_overpermissive_failure

Aggregate (390 events, summaries/aggregate_summary.json):
  - n_scored_events: 390
  - mean prob_reliable ~0.8195, median ~0.8644, min ~5.6e-7, max 1.0
  - accepted at tau=0.825: 273/390 = 70.0%

Per-bag accepted fraction at 0.825 (from notes / aggregate):
  - dusk_barge ~0.736; dusk_mooring ~0.778; dusk_party_glare ~0.881;
    move_pass_launch ~0.592; night_bridge ~0.618; night_tanker ~0.641

Class-level failure pattern (systemic, n>=4 where noted):
  - Over-accepting infrastructure / scene clutter: rope, bridge, antenna crane,
    crane, person, pier bridge, many buildings.
  - Under-scoring / rejecting watercraft: tugboat, sailboat, ferry yacht,
    tugboat ferry, ship/barge-like cases, etc.

Interpretation: v3 is not ready for calibration or activation; failure is not
limited to one bag or threshold tuning — model/labels/features/negatives need
diagnosis first.


14. Detection class-label usage clarification
--------------------------------------------------------------------------------
We are not optimizing strict object-classification accuracy.

Predicted class names are semantic/context cues feeding class-conditioned rules
and diagnostics.

Human review (GUI) captures class_label_assessment:
  class_correct, class_close_enough, class_wrong_but_context_useful,
  class_wrong_and_misleading, class_not_important, unsure_class

Primary label remains trust usefulness:
  useful_clear / useful_degraded / ambiguous / not_useful

This distinction matters for future v3/v4 label rules and features — wrong class
with useful context vs right class with misleading trust impact are different
failure modes.


15. Manual v3 failure review GUI packet
--------------------------------------------------------------------------------
Packet path:
  test/run_v3_inactive_sixbag_benchmark_20260420/manual_v3_failure_review_gui_packet/

Selected examples: 82 candidates total
Strata counts (from packet_manifest.json):
  A_high_score_suspicious_scene_clutter: 23
  B_low_score_watercraft: 15
  C_v3_accept_scene_vs_v2_reject: 10
  D_degraded_scene_cases: 10
  E_detector_segmenter_disagreement: 10
  F_control_good_useful_cases: 7
  G_control_bad_rejected_cases: 7

GUI script: scripts/review_v3_failure_gui.py
Analyzer script: scripts/analyze_v3_failure_review_labels.py

Purpose: fast targeted human review of high-value failure cases tied to the
inactive six-bag over-permissive diagnosis.

GUI run command (from repo root camera_phase3_restart):
  cd ~/catkin_ws/src/4WD_description/src/camera/camera_phase3_restart
  python3 scripts/review_v3_failure_gui.py --packet test/run_v3_inactive_sixbag_benchmark_20260420/manual_v3_failure_review_gui_packet

GUI usability: the usability-oriented feature set described in project state
is already implemented — Next/Prev/Save/Save&Next, large notes field,
multi-select issue tags, separate radio groups for trust vs class/detection/
segmentation/context axes (trust remains single-choice per review step),
keyboard shortcuts, autosave and CSV backup rotation. Status: applied (not pending).


16. Current immediate task / user role
--------------------------------------------------------------------------------
Immediate step: the user labels the targeted GUI packet (82 examples).

Focus areas:
  - High-score clutter false positives
  - Low-score useful watercraft
  - Detector vs segmenter disagreement cases
  - Degraded-but-useful scenes
  - Class label misleading vs close-enough cases

Guidance: do not try to label every frame perfectly; use notes and issue tags
liberally to capture nuance for downstream analysis.


17. After user labeling: next technical steps
--------------------------------------------------------------------------------
A. Analyze user labels
   - Run: python3 scripts/analyze_v3_failure_review_labels.py --packet <packet_dir>
   - Summarize likely false positives, false negatives, class-label issues,
     and voted fix hypotheses from issue tags.

B. Decide fix path (examples)
   - v3 label-rule revision
   - v3.1 / v4 hard-negative augmentation
   - class/group feature additions
   - training objective / sample-weight changes
   - model input feature expansion

C. Do NOT calibrate or activate current v3
   - Current v3 is over-permissive; calibration alone is unlikely to fix
     generic/clutter over-scoring.

D. After a fix direction is chosen and implemented
   - Regenerate labels if needed → distribution review → train in a NEW
     outputs/phase5_reliability/run_* folder → offline evaluation → inactive
     one-bag → inactive six-bag → only then consider calibration/promotion.

E. Later robustness
   - Run the user’s premade real-world/image-level perturbation script after a
     corrected v3 model plus calibration and clean inactive bag evidence exist.


18. Safety / immutability status
--------------------------------------------------------------------------------
- v2 remains active (labels, checkpoint, tau, operating point).
- v3 inactive (not wired into active operating point JSON).
- No active operating point change; no paired_stack change; no active checkpoint
  replacement.
- No image-level perturbation benchmark run; no premade real-world perturbation
  script run in this track.
- No v3 activation.


19. Key artifact index
--------------------------------------------------------------------------------
Active configs
  configs/active_reliability_operating_point.json — packaged v2 tau, paths, metrics
  configs/paired_stack.yaml — DINO + Mask2Former + cleanup defaults

v2 / current references
  data/labels/reliability_proxy_v2_dino_mask2former.jsonl — active proxy labels
  configs/label_spec_reliability_v2.yaml — active label spec
  outputs/phase5_reliability/run_interactfeat_v20_20260416/ — active v2 training run
  test/run_characterize_sixbag_active_20260419/ — v2 six-bag characterize reference
  test/run_benchmark_full_20260416/ — baseline six-bag bundle
  test/run_benchmark_full_cleanup_20260417/ — cleanup-ON six-bag bundle

v3 labels / manifests
  configs/label_spec_reliability_v3.yaml — v3 graded rule spec (draft_inactive)
  data/paired/dino_mask2former/v3_label_inputs/proposal_paired_manifest_v3_enriched.jsonl — enriched inputs
  data/paired/dino_mask2former/v3_label_inputs/V3_ENRICHED_MANIFEST_FINDINGS.md — export findings
  data/paired/dino_mask2former/v3_label_inputs/v3_enriched_manifest_report.json — field stats
  data/paired/dino_mask2former/v3_label_inputs/v3_enriched_manifest_dry_run_summary.json — dry-run proof
  data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1.jsonl — generated v3 labels
  data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1_summary.md — label gen summary
  data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1_report.json — machine report
  data/labels/v3_distribution_review/V3_DISTRIBUTION_REVIEW_FINDINGS.md — pre-train distribution gate
  data/paired/dino_mask2former/v3_label_inputs/synthetic_perturbation_audit/SYNTHETIC_PERTURBATION_AUDIT_FINDINGS.md — rule stress test
  data/paired/dino_mask2former/v3_label_inputs/synthetic_perturbation_audit/synthetic_perturbation_audit_summary.json — machine summary

v3 training
  configs/phase5_reliability_train_v3_enriched_v1.yaml — v3 training config
  outputs/phase5_reliability/run_v3_enriched_v1_20260420/summary.json — run summary
  outputs/phase5_reliability/run_v3_enriched_v1_20260420/checkpoint_best_pr_auc.pt — selected v3 weights
  outputs/phase5_reliability/run_v3_enriched_v1_20260420/checkpoint_best.pt — degenerate min-BCE (do not use)

v3 offline evaluation
  outputs/phase5_reliability/run_v3_enriched_v1_20260420/offline_evaluation_calibration_prep/V3_OFFLINE_EVALUATION_CALIBRATION_PREP_FINDINGS.md — offline/calibration-prep narrative
  outputs/phase5_reliability/run_v3_enriched_v1_20260420/offline_evaluation_calibration_prep/ — tables + plots

inactive package
  outputs/phase5_reliability/run_v3_enriched_v1_20260420/inactive_v3_eval_package/ — quarantined v3 eval bundle
  .../inactive_v3_eval_config.yaml — inactive eval wiring
  .../inactive_v3_operating_point_candidates.json — offline threshold candidates
  .../inactive_v3_operating_point_RUNTIME_SCHEMA.json — inactive roslaunch shim

one-bag run
  test/run_v3_inactive_onebag_move_pass_launch_20260420/ — inactive v3 move_pass_launch dry run
  .../summaries/aggregate_summary.json — per-bag + char threshold stats
  .../inactive_v3_eval_metadata.json — run metadata + caveats

six-bag run
  test/run_v3_inactive_sixbag_benchmark_20260420/ — inactive v3 six-bag benchmark
  .../summaries/aggregate_summary.json — corpus-level + per-bag stats
  .../summaries/notes.txt — human-readable headline summary
  .../inactive_v3_benchmark_metadata.json — run metadata
  .../raw/events.jsonl — per-event stream (collector caveat on v2 fields)

GUI packet
  test/run_v3_inactive_sixbag_benchmark_20260420/manual_v3_failure_review_gui_packet/ — overlays + sheet + manifest
  .../REVIEW_GUIDE.md — reviewer rubric
  .../README_RUN_GUI.md — how to launch GUI / smoke
  .../packet_manifest.json — packet schema + counts
  .../selected_events/review_candidates.csv — candidate listing
  .../sheets/v3_failure_review_label_sheet.csv — 82-row label sheet

scripts
  scripts/review_v3_failure_gui.py — Tkinter review GUI
  scripts/analyze_v3_failure_review_labels.py — post-label CSV summaries
  scripts/build_v3_failure_review_gui_packet.py — packet builder
  scripts/eval_v3_checkpoint_offline.py — offline v3 checkpoint evaluation
  scripts/export_v3_label_input_manifest.py — enriched manifest exporter
  scripts/audit_v3_synthetic_perturbations.py — synthetic perturbation audit
  scripts/validate_trainer_soft_label_support.py — trainer soft-label checks

docs
  docs/PROXY_LABEL_RECALIBRATION_STUDY.md — v2 vs human + graded target rationale
  docs/CROSS_MODAL_CONSISTENCY_LITERATURE_AND_AUDIT_PLAN.md — literature + audit plan
  docs/DETECTION_CLASS_LABEL_USAGE_NOTES.md — class name vs trust labeling
  test/run_characterize_sixbag_active_20260419/manual_regime_review_packet/analysis/MANUAL_REVIEW_FINDINGS.md — n=25 manual review
  test/run_characterize_sixbag_active_20260419/v2_human_cross_modal_crosswalk/V2_HUMAN_CROSS_MODAL_CROSSWALK_FINDINGS.md — v2 vs human vs audit joins
  test/run_characterize_sixbag_active_20260419/cross_modal_audit/CROSS_MODAL_AUDIT_FINDINGS.md — first-pass audit

Prior control / narrative
  PROJECT_STATE.md — volatile active values + latest readiness sentence
  AGENT_HANDOFF.md — settled decisions + long-form evidence chain
  roadmap.md — milestone checklist + immediate next actions
  instructions.md — agent workflow + immutability reminders


20. Presentation bullets
--------------------------------------------------------------------------------
PRESENTATION BULLETS

- Built a USV camera reliability pipeline pairing Grounding DINO proposals with
  Mask2Former water context and a learned reliability head (14-D handcrafted
  features, MC dropout on the head).

- Kept proxy v2.0 + PR-AUC checkpoint + packaged tau ≈ 0.8823 as the unchanged
  active safe system; proposal cleanup remains ON.

- Ran stratified manual review and a cross-modal audit; the v2–human crosswalk
  showed binary v2 labels were too harsh versus human usefulness (esp. low-score
  useful cases).

- Designed v3 graded proxy labels (useful_clear / useful_degraded / ambiguous /
  not_useful) with class-conditioned rules grounded in that evidence.

- Exported cross-modal audit fields into an enriched v3 label-input manifest
  (4456 rows) so rules consume detector/segmenter consistency signals, not
  weaker reserved-skipped labels.

- Passed a manifest-level synthetic perturbation audit (rule behavior), then
  generated v3 JSONL labels and completed a distribution / training-readiness
  review (11/11 checks).

- Extended the trainer for soft targets (v2 compatibility preserved), then
  trained the first v3 model in outputs/phase5_reliability/run_v3_enriched_v1_20260420/.

- Offline calibration-prep showed suspicious score geometry: not_useful vs
  useful_degraded poorly separated, generic_other mis-ranked, non-monotonic top
  calibration bins — readiness flagged metrics_suspicious.

- Packaged an explicitly inactive v3 eval bundle (tau_char 0.825 only) and ran
  inactive one-bag then inactive six-bag replays — plumbing works; behavior is
  systematically over-permissive on real bags.

- Built an 82-example GUI review packet stratified for clutter FP, watercraft FN,
  cross-modal disagreement, and controls — next step is human labels → analyzer
  → choose a fix path (rules/features/negatives/objective), not activation.

- v2 remains the only runtime-trust path; image-level / real-world perturbation
  testing stays deferred until after a corrected model + calibration + clean
  inactive bag evidence.

================================================================================
END OF REPORT
================================================================================

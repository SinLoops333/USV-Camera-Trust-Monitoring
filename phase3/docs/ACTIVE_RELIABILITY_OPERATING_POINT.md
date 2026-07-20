# Active reliability operating point (Phase 5)

**Status:** Evidence-backed default for proposal–context **reliability classification** after interaction features and threshold calibration (2026-04).

## What is packaged

| Item | Choice |
|------|--------|
| Proposal branch | Grounding DINO |
| Context branch | Mask2Former (ADE → binary water) |
| Labels | Proxy **v2.0** — `data/labels/reliability_proxy_v2_dino_mask2former.jsonl` |
| Features | Handcrafted **14-D** (includes **3 interaction terms** in `paired/fusion/fusion_head.py`) |
| Checkpoint selection | **`checkpoint_best_pr_auc.pt`** (validation **PR-AUC**), not min-BCE |
| Decision threshold | **Validation-calibrated**, not **0.5** |

## Why not min-BCE or t=0.5?

- **Min validation BCE** often collapses to **all-negative** predictions at 0.5 for this head; **PR-AUC** tracks ranking quality and aligns better with rare positives.
- After interaction features, **score calibration** shifted: **0.5** is a poor default cut; validation sweep shows better operating points at **higher** probabilities.

## Active default threshold criterion

**Criterion:** `max_min_precision_recall` (maximize **min(precision, recall)** on the validation split).

**Value:** `decision_threshold ≈ 0.8823` (see JSON for full precision).

**Rationale:** The **max-F1** criterion selected **t ≈ 0.98**, which is **brittle** (small drift changes decisions). **max_min(P,R)** gives a **balanced** precision/recall trade on validation (F1 ≈ 0.44) and a threshold closer to the observed score mass.

Alternatives are recorded in the same JSON under `alternate_calibration_options` (max F1, min precision 0.5 with max recall).

## Artifact locations

| File | Role |
|------|------|
| `configs/active_reliability_operating_point.json` | **Canonical** pointer: checkpoint path, threshold, metrics snapshot, configs |
| `outputs/phase5_reliability/run_interactfeat_v20_20260416/operating_point.json` | Copy tied to the training **run_id** |
| `outputs/phase5_reliability/run_interactfeat_v20_20260416/checkpoint_best_pr_auc.pt` | **Active default weights** |
| `outputs/phase5_reliability/run_interactfeat_v20_20260416/threshold_calibration_standalone.json` | Source sweep output |

**Relocating the repo:** Update `project_root` in `active_reliability_operating_point.json` or pass `--project-root` to the eval utility.

## Loading for eval / integration

- **Library:** `training/reliability_operating_point.py` — prefer **`PackagedReliabilityRuntime`** for any inference-style path: it loads the **PR-AUC** checkpoint and **`active_decision_threshold`** from the packaged JSON (default path `configs/active_reliability_operating_point.json`). On construction it prints a **one-time stderr banner** (operating point path, checkpoint, selection criteria, threshold, `run_id`) so defaults are never silent. Lower-level helpers: `load_operating_point`, `load_reliability_model_from_checkpoint`, `active_decision_threshold`, `probs_to_reliable`, `collect_probabilities`.
- **Runtime / ROS hook (minimal):** `runtime/packaged_reliability_entry.py` — call **`open_packaged_reliability()`** once, then **`score_aligned_record(rt, path)`** per aligned JSON; same behavior as constructing **`PackagedReliabilityRuntime`** with project-root defaults.
- **Runtime CLI (one record):** `PYTHONPATH=. python3 runtime/score_aligned_record_cli.py --aligned-json <path>` — prints structured JSON (probability + decision + policy echo); stderr banner on load.
- **ROS 1 (wider `4WD_description` package):** `rosrun 4WD_description camera_phase3_reliability_node.py` — subscribes to **`/camera/phase3/aligned_record_path`** (`std_msgs/String`, filesystem path to one aligned JSON); publishes **latched** **`/camera/phase3/prob_reliable`** (`Float32`) and **`/camera/phase3/reliable`** (`Bool`) so late subscribers see the last score. Params: `~phase3_project_root`, `~operating_point` (optional override), `~device`, plus `~aligned_record_path_topic`, `~prob_topic`, `~reliable_topic`. If `rospkg` cannot resolve the package, set **`~phase3_project_root`** or env **`CAMERA_PHASE3_RESTART`**.
- **Launch:** `roslaunch 4WD_description camera_phase3_reliability.launch` — same defaults as the node; override via launch args (`phase3_project_root`, `operating_point`, `device`, `aligned_record_path_topic`, `prob_topic`, `reliable_topic`). Optional inclusion in the Phase 2 camera pipeline: `roslaunch 4WD_description camera_phase2_pipeline.launch enable_phase3_reliability:=true` (plus `phase3_*` pass-through args). **Note:** run `roscore` from a **separate** terminal (or bare `/opt/ros/noetic/bin/roscore`); starting `roscore` in the same shell after `source devel/setup.bash` can reset `ROS_PACKAGE_PATH` and break `roslaunch` package resolution.
- **Smoke / path replay:** `roslaunch 4WD_description camera_phase3_reliability_smoke.launch` — starts the reliability node plus `camera_phase3_aligned_path_replay_node.py`, which publishes existing `aligned_record_path` strings from the DINO+Mask2Former manifest (default first 3 rows). Non-empty `replay_aligned_json` overrides and publishes one path. **Replay-only:** `rosrun 4WD_description camera_phase3_aligned_path_replay_node.py` with private params `~aligned_json` or `~manifest_jsonl`, `~manifest_limit`, `~interval_sec`, `~startup_delay`.
- **Live aligned producer:** `camera_phase3_live_aligned_producer_node.py` subscribes to a camera image (`~image_transport`=`compressed` or `raw`), runs **paired_stack** Grounding DINO + Mask2Former (loaded on **first frame**), `compute_proposal_aligned_context`, writes `ProposalContextPair` JSON under `outputs/ros_live_runtime/aligned/`, publishes absolute paths on `/camera/phase3/aligned_record_path`. **E2E launch:** `roslaunch 4WD_description camera_phase3_live_e2e.launch` (includes packaged reliability node). Default image topic matches the USV stack: **CompressedImage** `/center_camera/image_color/compressed`. Params: `~phase3_project_root`, `~paired_stack_yaml`, `~inference_device`, `~max_rate_hz`, `~proposal_policy` (`best`|`all`), `~save_context_patches`, image topic args. Desk test: see comments in `launch/camera_phase3_live_e2e.launch` (`image_publisher` needs a **positional** filename and `__name:=...`; subscribe to `/name/image_raw`).
- **Bag eval (`scripts/run_phase3_bag_eval.sh`):** default **--protocol characterize** passes **1.0 Hz** `max_rate_hz` into `camera_phase3_bag_eval_session.launch` for denser, trustworthy single-bag characterization. Use **--protocol light** (0.2 Hz) for long-session-style sparsity; **`run_phase3_benchmark_bundle.sh`** invokes **light** so multi-bag evidence bundles stay comparable to prior runs. Plain `roslaunch ... camera_phase3_bag_eval_session.launch` without overrides still defaults to **0.2 Hz** (unchanged).
- **CLI validation replay:**  
  `PYTHONPATH=. python3 training/eval_reliability_operating_point.py`  
  Defaults to `configs/active_reliability_operating_point.json`.
- **CLI batch scoring (manifest → CSV):**  
  `PYTHONPATH=. python3 training/score_reliability_manifest.py --manifest data/paired/dino_mask2former/proposal_paired_manifest.jsonl`  
  Uses the same packaged defaults; optional `--also-legacy-0p5` adds reference columns only.

## Baselines vs active

- **v2.1 labels**, YOLO + waterseg stacks, **BCE-best** checkpoints, and **t=0.5** remain available for comparison; they are **not** the active default.
- Training still logs **t=0.5** metrics for continuity; **operational** decisions should use the **packaged threshold**.

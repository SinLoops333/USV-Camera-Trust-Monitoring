# Evaluation protocol

Source of truth for how bag-based evaluation is run in Phase 3. This consolidates the rules currently encoded in `scripts/run_phase3_bag_eval.sh` (header), `scripts/run_phase3_benchmark_bundle.sh` (header), and the per-run `protocol_*_notes.txt` / `stabilization_summary.json` / `summaries/notes.txt` files.

---

## 1. Two protocols

| Protocol | Purpose | `max_rate_hz` | Default in |
|---|---|---|---|
| **characterize** | Denser single-bag sampling for focused studies. Produces trustworthy per-bag statistics that survive repeats. | **1.0** | `scripts/run_phase3_bag_eval.sh` (default) |
| **light** | Sparse multi-bag sampling. Matches long-session / historical evidence bundles so runs stay comparable. | **0.2** | `scripts/run_phase3_benchmark_bundle.sh` (always) |

`--max-rate-hz X` wins over `--protocol` when set. The launch file default remains `max_rate_hz=0.2` in `camera_phase3_bag_eval_session.launch`; scripts pass the protocol-derived value to the launch as an explicit arg, so changing protocol does **not** touch live-E2E / bag-E2E launch defaults.

---

## 2. When to use each

- **Single-bag focused study** (investigating one bag's behavior, ablations on one bag, before/after change on one bag) → **characterize**.
- **Multi-bag comparable evidence bundle** (six-bag benchmark, cleanup A/B across bags, threshold sweep across bags) → **light**.
- Mixing protocols across a single comparison is not allowed; always diff like-for-like.

---

## 3. Scripts

### `scripts/run_phase3_bag_eval.sh`

Bag-eval driver used for both single-bag and custom runs. Orchestrates a `roslaunch` session and sequential `rosbag play` over one or more bags, then writes JSONL events + per-bag and aggregate summaries.

Relevant flags (see script header for the full list):

- `--out DIR` — output directory. Required.
- `--rate 0.5` — bag replay rate.
- `--duration BAG_SECONDS` — bag-timeline cap per bag.
- `--warmup SEC` — wall-clock warmup before play (script default 120, but practice varies; see §5).
- `--paired-stack YAML` — defaults to `configs/paired_stack.yaml`.
- `--protocol {characterize|light}` — selects `max_rate_hz`. Default **characterize**.
- `--max-rate-hz X` — explicit override.
- `--keep-master` — do not stop the roscore the script started.

Defaults: protocol = characterize, `max_rate_hz` = 1.0, paired stack = active (`configs/paired_stack.yaml`, cleanup ON).

### `scripts/run_phase3_benchmark_bundle.sh`

One-command full evidence-bundle orchestrator. Allocates `test/run_NNN/` if `--run-dir` is not given, and runs the bag list with **`--protocol light` (0.2 Hz)** baked in so bundles remain comparable to the historical evidence bundles.

- `--rate 0.5` — bag replay rate.
- `--duration BAG_SEC`, `--warmup 180` — default warmup higher than `run_phase3_bag_eval.sh`.
- `--paired-stack YAML`, `--keep-master`, `--run-dir PATH`.

For single-bag characterization, **use `run_phase3_bag_eval.sh` instead** (its defaults are the characterize protocol).

### Summarization / diff / threshold sweep

- `scripts/summarize_phase3_bag_eval.py` → `summaries/per_bag_summary.json` + `summaries/aggregate_summary.json` (schema `phase3_aggregate_summary_v2`, dual-threshold).
- `scripts/package_phase3_evidence_bundle.py` → `run_manifest.json` + config snapshot + env info.
- `scripts/compare_phase3_benchmark_cleanup.py` → `comparison_vs_<baseline>/comparison_summary.json` + comparison plots.
- `scripts/threshold_sensitivity_from_events.py` → per-bag + aggregate threshold sweep over `events.jsonl`.
- `scripts/summarize_cleanup_ab_slice.py` → slice-level `slice_metrics.json`.

---

## 4. `max_rate_hz` behavior

`max_rate_hz` is the **producer-side** sampling rate cap. Higher values mean more aligned records per second (denser events), not faster bag replay (that is controlled by `--rate`).

- `max_rate_hz=0.2` → ~1 aligned record per 5 seconds of bag time. Historical multi-bag bundles.
- `max_rate_hz=1.0` → ~1 aligned record per 1 second of bag time. Dense single-bag characterization.

The launch file default stays `0.2` so any un-overridden invocation matches legacy behavior. The scripts pass `max_rate_hz` explicitly based on protocol.

---

## 5. Why sparse 0.2 Hz night_bridge was too noisy

Observed across three sparse repeats (`test/run_night_bridge_cleanup_variance_20260417/repeat_{01,02,03}/`):

- `n_scored_events` ∈ [10, 13].
- `mean_prob_reliable` ∈ [0.19, 0.51].
- `packaged_n_reliable` ∈ [1, 3].

That range is wide enough that any single sparse night_bridge run can mislead. The reason is that sparse sampling on a low-event-density bag can over-index on a handful of events that happen to clip a lot (or miss) challenging moments.

Characterize / 1.0 Hz (`test/run_night_bridge_eval_maxrate1hz_20260417/stabilization_summary.json`) produces 69 scored events with `mean_prob_reliable` 0.488, `packaged_n_reliable` 21 (`packaged_fraction_reliable` 0.304). The distribution is stable and diffable.

**Rule:** use characterize for any focused night_bridge study (or any bag where sparse sampling produces low event counts).

---

## 6. Why characterize / 1.0 Hz is preferred for focused single-bag work

- More events → lower variance, tighter per-bag statistics.
- Produces distributions comparable across repeats (unlike the sparse baseline).
- Packaged threshold decisions are meaningful — fraction-reliable and event-interval plots stabilize.
- Diff-friendly: the canonical characterize reference (`test/run_night_bridge_characterize_reference_20260417/`) can serve as a baseline for future night_bridge-specific work.

**Rule:** single-bag focused study → characterize. Do not diff a characterize run against a light-protocol run.

---

## 7. Known caveat — wall-clock gating and "models ready"

`run_phase3_bag_eval.sh` polls `launch.log` for `[phase3_live] models ready` before starting `rosbag play`. **The producer only loads proposal and context model weights on the first image**, so the "models ready" line usually appears after replay begins. The pre-bag poll will typically print a warning on valid runs.

**Practical consequences:**

- Do not abort a run just because the pre-bag warning fires. Trust `launch.log` content and the event counts in `events.jsonl`.
- Choose warmup accordingly. 120s (script default) is fine for rapid iteration on warm machines; 180s (bundle default) is safer; 300s is the historical choice for full evidence bundles; **360s** was required on the reference night_bridge machine when a 300s dry run under-scored because weights were not ready until ~368s from node start. If summaries look artificially sparse, increase warmup.

---

## 8. Canonical reference runs

- `test/run_night_bridge_characterize_reference_20260417/` — **canonical characterize reference** for night_bridge. Use as diff base. Metrics live in `raw/` (`events.jsonl`, `per_bag_summary.json`); there is no `summaries/` subfolder at this path yet (intentional — reference only).
- `test/run_characterize_sixbag_active_20260419/` — **canonical six-bag characterize reference** for the active stack (characterize / 1.0 Hz, 60 s/bag, warmup 360 s, cleanup ON). Combined session under `raw/`; per-bag copies under `<bag_id>/raw/`; human summary `summary/CHARACTERIZE_SIXBAG_FINDINGS.md`; post-process via `scripts/summarize_characterize_sixbag.py` if re-splitting after a manual `events.jsonl` edit. Optional **regime diagnosis** (classes + aligned geometry, no protocol change): `diagnostics/` + `scripts/diagnose_characterize_sixbag_regimes.py`.
- `test/run_benchmark_full_20260416/` — **baseline six-bag bundle** (no cleanup; light protocol). Contains `threshold_sensitivity/` and `manual_adjudication_packet/`.
- `test/run_benchmark_full_cleanup_20260417/` — **cleanup-ON six-bag bundle** + `comparison_vs_benchmark_full_20260416/`.

Other `test/run_*/` folders (cleanup A/B slice, night_bridge 1Hz stabilization, night_bridge variance repeats) are evidence and also must not be overwritten.

---

## 9. Record everything

Every run folder must carry enough metadata to reproduce itself:

- `run_manifest.json` (schema `phase3_evidence_bundle_v1`) — bag list, rates, warmup, protocol / `max_rate_hz`, image topic, paired stack config, operating-point pointer.
- `command_log.txt` — exact invocation.
- `config_snapshot/` — copies of `paired_stack.yaml` and `active_reliability_operating_point.json` (or the paired stack used).
- `env/` — pip freeze / ROS env.
- `raw/ros_live_runtime/` — per-run snapshot of the producer scratch area (so `outputs/ros_live_runtime/` can be re-used for the next run without losing evidence).

Never overwrite a prior run folder. Use a new dated folder name when re-running.

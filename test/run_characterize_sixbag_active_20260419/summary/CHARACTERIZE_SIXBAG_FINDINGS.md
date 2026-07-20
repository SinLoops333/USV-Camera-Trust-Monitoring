# Six-bag characterize findings (active stack)

## Why this run exists

The project had a **canonical single-bag** dense characterize reference for `night_bridge` only (`test/run_night_bridge_characterize_reference_20260417/`). Sparse multi-bag **light** protocol bundles (0.2 Hz) are appropriate for comparable historical benchmarks but do not provide the same per-bag statistical density as **characterize** (~1.0 Hz producer cap) for every regime.

This run applies the **same characterize protocol** to **all six** `newbags_2021` benchmark bags under the **current active** Phase 3 stack (Grounding DINO + Mask2Former, proxy v2.0, 14-D interaction features, PR-AUC checkpoint, packaged threshold ≈ 0.8823, proposal cleanup **ON**). It is the dense cross-bag characterization reference for the active system.

## Exact protocol

| Setting | Value |
|--------|--------|
| Script | `scripts/run_phase3_bag_eval.sh` |
| Eval protocol | `characterize` (default; **not** passed as a flag) |
| Effective `max_rate_hz` | **1.0** (from protocol; no `--max-rate-hz` override) |
| Paired stack | `configs/paired_stack.yaml` (cleanup ON) |
| Rosbag replay `--rate` | **0.5** |
| `--duration` (bag timeline) | **60** s per bag |
| `--warmup` (wall clock before play) | **360** s |
| Image topic | `/center_camera/image_color/compressed` |

**Exact bag paths**

- `/home/sinloops/bags/usv/newbags_2021/dusk_barge.bag`
- `/home/sinloops/bags/usv/newbags_2021/dusk_mooring.bag`
- `/home/sinloops/bags/usv/newbags_2021/dusk_party_glare.bag`
- `/home/sinloops/bags/usv/newbags_2021/move_pass_launch.bag`
- `/home/sinloops/bags/usv/newbags_2021/night_bridge.bag`
- `/home/sinloops/bags/usv/newbags_2021/night_tanker.bag`

**Command** (also in `../command_log.txt`):

```bash
./run_phase3_bag_eval.sh \
  --out <run_dir>/raw \
  --rate 0.5 --duration 60 --warmup 360 \
  <six bags as above>
```

**Caveat:** The driver may print `models ready not seen in launch.log` during the warmup poll because weights load on the **first image** after play starts. This run completed with **379** scored events across six bags; see `raw/launch.log` and per-bag `events.jsonl` if replay needs verification.

## Per-bag results

Midband counts count **unreliable** events only, with `low_midband`: 0.50 ≤ p &lt; 0.65, `high_midband`: 0.65 ≤ p &lt; τ_packaged (≈0.8823). Cleanup stats are from aligned `pair_meta.dino_proposal_cleanup_stats` (see `cleanup_slice_summary.json` per bag).

| bag | n_scored | mean p | median p | pkg n / frac | char@0.5 n / frac | low_mb | high_mb | mean n_suppr | total suppr | notes |
|-----|----------|--------|----------|--------------|-------------------|--------|---------|--------------|-------------|-------|
| dusk_barge | 57 | 0.463 | 0.449 | 0 / 0.00 | 5 / 0.088 | 5 | 0 | 3.00 | 171 | few packaged-positive |
| dusk_mooring | 41 | 0.502 | 0.467 | 2 / 0.049 | 4 / 0.098 | 1 | 1 | 0.73 | 30 | few packaged-positive |
| dusk_party_glare | 41 | 0.968 | 1.000 | 35 / 0.854 | 41 / 1.000 | 1 | 5 | 2.63 | 108 | strong / ceiling-like |
| move_pass_launch | 50 | 0.535 | 0.500 | 0 / 0.00 | 25 / 0.500 | 24 | 1 | 1.78 | 89 | **midband-heavy** (low band) |
| night_bridge | 90 | 0.428 | 0.463 | 17 / 0.189 | 42 / 0.467 | 6 | **19** | 2.10 | 189 | **high-midband-heavy** |
| night_tanker | 100 | 0.451 | 0.418 | 0 / 0.00 | 21 / 0.210 | 21 | 0 | 4.66 | 466 | few packaged-positive; high cleanup volume |

**Aggregate (379 events):** packaged fraction reliable (weighted) ≈ **0.142**; characterization@0.5 fraction ≈ **0.364**.

## Strongest and weakest bags (at packaged threshold)

- **Strongest (packaged reliability):** **dusk_party_glare** — 35/41 packaged-reliable (~0.85). Mean/median scores sit at the top of the calibrated range; this regime is an outlier vs the other five bags.
- **Weakest (packaged reliability):** **dusk_barge**, **move_pass_launch**, **night_tanker** — **0** packaged-reliable events in this 60 s window (conservative head + τ≈0.88). **dusk_mooring** is only slightly better (2/41).
- **Relative “least bad” among non-glare bags:** **night_bridge** — 17/90 packaged-reliable (~0.19), the only non-glare bag with double-digit packaged positives in this run.

## Midband-heavy bags

- **High-midband (0.65–τ):** **night_bridge** dominates with **19** high-midband unreliable events (vs 6 low-midband). This is where scores cluster *below* the packaged gate but *above* 0.65 — the primary “uncertainty band” under the active threshold.
- **Low-midband (0.5–0.65):** **move_pass_launch** has **24** low-midband events (half of all scored events in that bag) — scores are systematically below 0.65 but often still above 0.5 characterization.
- **dusk_party_glare:** only **6** midband rows total; not midband-heavy in the same sense (most mass is above τ).

## Proposal cleanup

Per-bag **mean n_suppressed** ranges from **~0.73** (dusk_mooring) to **~4.66** (night_tanker), with a simple mean across bags of **~2.48** events. **Total suppressed boxes** scales with event count (e.g. night_tanker: 466 total). This is **stable and plausible** — same-class dedup is active everywhere; the spread reflects how many raw DINO boxes appear per scored proposal in each regime, not a broken cleanup path.

**Comparison:** The ~**2.1** mean suppressed/event on **night_bridge** here aligns in spirit with the ~**1.9**/event figure documented for the dedicated 1 Hz night_bridge slice in `docs/PROPOSAL_CLEANUP.md` (different session; not frame-matched).

## Does night_bridge still look special?

**Yes, but in a specific way:** After full six-bag characterize treatment, **night_bridge** is **not** the only bag with non-trivial packaged reliability (dusk_party_glare is far higher), but it is **distinctive for high-midband mass** — the largest count of unreliable events in **[0.65, τ)**. The historical single-bag reference (`test/run_night_bridge_characterize_reference_20260417/`) reported **83** events, **15** packaged-reliable (~0.181), **49** char@0.5 — different session length/cache, so **do not** frame-match counts; the qualitative point holds: night_bridge remains a **borderline-threshold** regime under the active operating point.

## Careful comparison vs `test/run_benchmark_full_cleanup_20260417/` (light / 0.2 Hz)

That bundle used **light** protocol (**max_rate_hz ≈ 0.2**), **~87** scored events total vs **379** here — **different sampling density and event counts by construction**.

**Regime-level trends that still align:**

- **dusk_party_glare** is the **easy / high-score** bag under both protocols.
- **Several bags** show **near-zero** packaged positives — conservative behavior at τ≈0.88 is not an artifact of one bag.
- **Do not** interpret raw count differences as “the model got worse/better” without matching protocol.

## Interpretation (questions 1–7)

1. **Dense characterization across six bags:** The active system is **regime-split**: one bag (party_glare) shows **saturated high** reliability scores; the others cluster **well below** the packaged gate with substantial **midband** mass (especially night_bridge and move_pass_launch).
2. **High-confidence / strong:** **dusk_party_glare** by a wide margin (packaged and characterization).
3. **Weak or ceiling-like:** **Ceiling-like** — party_glare. **Weak at packaged decision** — barge, move_pass_launch, tanker (0 packaged hits here); **night_bridge** is “weak-to-moderate” (0.19 packaged fraction).
4. **Many high-midband events:** **night_bridge** (19). Other bags have smaller high-midband counts in this window.
5. **night_bridge special after full characterize:** **Yes** — largest **high-midband** footprint; still one of the few bags with **meaningful packaged positives** outside party_glare.
6. **Cleanup stable:** **Yes** — non-zero suppression everywhere; means vary by scene complexity, not random collapse.
7. **Understanding change:** We no longer extrapolate from **one** dense bag or **sparse** six-bag numbers; we have a **single-session, dense, per-bag** table for the **active** stack.

## Recommended single next technical step

**Paper evidence organization** — consolidate figures, tables, and narrative using this run (`summary/`, `characterize_sixbag_summary.json`, plots) together with existing bundles (`test/run_benchmark_full_*`, adjudication, cleanup diff, threshold sensitivity). Dense six-bag characterization is complete; the next leverage is **documenting** regime behavior and conservative packaged decisions for the paper, **without** retraining or retuning the operating point.

*(Justification: roadmap intent is paper + controlled characterization; this run closes the “dense six-bag view” gap. Label/proxy recalibration and uncertainty extensions remain valid **later** topics once claims are written against the measured regime split.)*

## Artifacts

- Machine-readable aggregate: `characterize_sixbag_summary.json`
- Plots: `plots/*.png`
- Per-bag: `../<bag_id>/raw/` — `events.jsonl`, `events.csv`, `per_bag_summary.json`, `cleanup_slice_summary.json`, `launch.log`, `rosbag_<bag_id>.log`, `ros_live_runtime` remains under top-level `raw/` for the combined session

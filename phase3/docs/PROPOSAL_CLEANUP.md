# Grounding DINO proposal cleanup

Standalone design + evidence doc for the conservative same-class proposal cleanup that is **ON by default** in the active paired stack.

---

## 1. Why cleanup was added

After Grounding DINO was promoted to the active proposal branch, the 15-event **manual adjudication packet** (`test/run_benchmark_full_20260416/manual_adjudication_packet/`) was regenerated so reviewers could see the **full DINO proposal field** next to the selected scored panel. Two overlays were added per event:

- `visuals/<id>/full_dino_overlay.png` — all DINO boxes on the raw frame.
- `visuals/<id>/full_dino_plus_mask_overlay.png` — all DINO boxes on the Mask2Former water-mask tint (main reviewer view).

Reviewer labels in `sheets/adjudication_label_sheet.csv` — e.g. "some nested boxes on the same thing", "some nested boxes on each other especially for the skyscraper" — indicated that:

- **Detections were usually meaningful.** DINO was not hallucinating maritime content.
- **The quality problem was nested / duplicate same-class boxes on the same object.** One building or ship would attract multiple overlapping same-class proposals.

That pattern degrades the proposal-conditioned reliability signal by (a) inflating proposal counts per object, (b) producing near-duplicate rows in paired manifests, and (c) presenting the reliability head with redundant, weakly-discriminative examples.

Cleanup was added as a **conservative post-processing step inside the proposal adapter** to address this specific pattern, without touching the DINO model, prompts, thresholds, or the downstream training code.

---

## 2. Where cleanup is implemented

- Config knobs: `configs/paired_stack.yaml` → `proposal_branch.grounding_dino.proposal_cleanup`.
- Cleanup-OFF A/B variant: `configs/paired_stack_cleanup_ab_off.yaml` (identical except `enabled: false`).
- Implementation: `paired/adapters/dino_proposal_cleanup.py` — `DinoProposalCleanupConfig.from_mapping()` + `apply_dino_proposal_cleanup(proposals, cfg) -> (kept, stats)`.
- Integration point: `paired/adapters/grounding_dino_hf.py` → `GroundingDinoHFAdapter.predict_frame` applies cleanup **after** HF `post_process_grounded_object_detection`.

Because cleanup runs inside the adapter, **all consumers see the same proposal field**: offline export (`paired/pipelines/export_branch_outputs.py`), the live producer node, and any adjudication re-inference.

Per-event cleanup stats are carried through to the aligned record's `pair_meta.dino_cleanup` (`n_raw`, `n_kept`, `n_suppressed`) so downstream summarizers can surface them without re-running the adapter.

---

## 3. Algorithm (conservative, class-aware, score-ordered)

1. Sort DINO proposals by score descending.
2. Walk the list; for each candidate, compare against boxes already kept.
3. **Suppress** the candidate when a higher-scoring **same-class** kept box:
   - has IoU with the candidate ≥ `duplicate_iou_min`, OR
   - "contains" the candidate, measured by `_containment_strength` (`inter / min(area_a, area_b)`) ≥ `contain_min_ratio` *and* the candidate's area ≥ `contain_min_area_px`.
4. Otherwise keep the candidate.

This is a **same-class** step. Cross-class overlaps (e.g., "ship" + "tugboat" on the same hull) are **not** suppressed. It is also **score-ordered greedy**, not NMS by IoU only — containment catches nested small boxes that plain IoU misses.

---

## 4. Config knobs and defaults

From `configs/paired_stack.yaml`:

```yaml
proposal_branch:
  grounding_dino:
    proposal_cleanup:
      enabled: true
      require_same_class: true
      contain_min_ratio: 0.92
      duplicate_iou_min: 0.65
      contain_min_area_px: 400.0
```

| Knob | Default | Role |
|---|---|---|
| `enabled` | `true` | Master switch. A/B variant at `configs/paired_stack_cleanup_ab_off.yaml` sets this to `false`. |
| `require_same_class` | `true` | Cross-class suppression is disabled by design. |
| `duplicate_iou_min` | `0.65` | IoU threshold above which a same-class candidate is treated as a duplicate of a kept box. |
| `contain_min_ratio` | `0.92` | Containment strength (`inter / min(area)`) above which a nested same-class candidate is suppressed. |
| `contain_min_area_px` | `400.0` | Minimum candidate area (px²) required before containment suppression applies. Prevents tiny specks from being collapsed into large boxes. |

**Default values were chosen to be conservative.** They address obvious nested/duplicate cases without touching distinct-object structure.

---

## 5. Cleanup-off A/B config

`configs/paired_stack_cleanup_ab_off.yaml` is identical to the active stack except `proposal_cleanup.enabled: false`. It exists specifically to produce "before cleanup" branches of A/B diffs without rewriting the active config. Do not use it as the live default; use it only when running a named A/B comparison.

---

## 6. Evidence supporting "cleanup ON"

### Small slice A/B

- `test/run_cleanup_ab_night_bridge_20260416/` — dusk_mooring and night_bridge with and without cleanup; `visuals/` show suppressed nested boxes cleanly.

### Per-event stats on the 1 Hz night_bridge run

`test/run_night_bridge_eval_maxrate1hz_20260417/slice_metrics.json` under `dino_cleanup_from_aligned_pair_meta` on 69 events:

- `mean_n_raw` 9.45, `mean_n_kept` 7.55, `mean_n_suppressed` 1.90.
- `total_suppressed` 131 across the run.

Mean ~1.9 suppressed per event matches the "nested same-class on one object" pattern reviewers flagged.

### Full six-bag diff

- `test/run_benchmark_full_20260416/` (baseline, cleanup OFF) vs `test/run_benchmark_full_cleanup_20260417/` (cleanup ON).
- `summaries/aggregate_summary.json` (cleanup ON): 87 scored events, `packaged_fraction_reliable` 0.184, `characterization_fraction_reliable` 0.414.
- `summaries/aggregate_summary.json` (baseline): 90 events, `packaged_fraction_reliable` 0.178, `characterization_fraction_reliable` 0.456.
- Comparison: `test/run_benchmark_full_cleanup_20260417/comparison_vs_benchmark_full_20260416/comparison_summary.json`.

Event counts drop slightly (as expected — fewer duplicates produce slightly fewer scored rows), but packaged-threshold fraction reliable is essentially stable. Cleanup is a **conservative** intervention; absolute metric shifts are modest on the six-bag benchmark. That is the intended behavior.

### Conclusion

- Cleanup does what it was designed to do: suppress nested same-class duplicates.
- It does **not** collapse distinct objects.
- Packaged-threshold behavior is stable with cleanup ON; the current default is correct.

**Rule: leave cleanup ON. Do not tune the knobs casually.**

---

## 7. Caveats

- **Do not over-collapse distinct objects.** The defaults are deliberate. Raising `duplicate_iou_min`, `contain_min_ratio`, or `require_same_class=false` risks merging separate vessels, buildings, or structures.
- **Do not tune cleanup thresholds casually.** Any change must be accompanied by:
  1. A fresh slice A/B (`test/run_cleanup_ab_*`).
  2. A full six-bag diff against `test/run_benchmark_full_cleanup_20260417/`.
  3. A decision doc explaining why the change was needed.
- **Cleanup is conservative same-class dedup, not a model change.** It does not re-classify, it does not adjust scores, and it does not touch the DINO prompt or thresholds.
- **Cross-class duplication is by design not handled.** If "ship" and "tugboat" both land on the same hull, both are kept. Treating that case would require class-equivalence decisions that belong in prompt design, not cleanup.
- **Cleanup is not a substitute for label recalibration.** Under DINO + Mask2Former the proxy v2 rules may still need recalibration (see `docs/DECISION_DEFAULT_CONTEXT_MASK2FORMER.md`); cleanup does not fix that.
- **Cleanup stats live in `pair_meta.dino_proposal_cleanup_stats`** in aligned records (see `summarize_cleanup_ab_slice.py`). When reporting cleanup effects, read from there rather than re-running the adapter.
- **Dense six-bag regime diagnosis** (`test/run_characterize_sixbag_active_20260419/diagnostics/`): high **mean n_suppressed** or suppression ratio tracks **proposal clutter** (many raw boxes per frame) and **same-class duplication pressure**; it does **not** by itself predict low `prob_reliable` — compare dusk_party_glare (strong scores) vs night_tanker (high suppression, weak scores).
- **Adjudication overlays:** if you regenerate the adjudication packet after a cleanup change, the `full_dino_*` overlays will reflect the new cleanup state. Do not compare pre-cleanup packet overlays with post-cleanup aligned records for the same frame and call it a diff.

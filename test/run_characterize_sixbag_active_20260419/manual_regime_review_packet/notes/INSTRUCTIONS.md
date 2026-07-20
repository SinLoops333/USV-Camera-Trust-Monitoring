# Manual regime review packet (~25 events)

## What this is

A **stratified** sample from `test/run_characterize_sixbag_active_20260419/` so a human can judge whether **proxy labels** and **reliability scores** match maritime camera-trust intent **before** any label recalibration, feature work, or threshold change.

## Regimes covered

| Prefix | Intent |
|--------|--------|
| `DPG_POS_*` | Strong packaged positives (dusk_party_glare) — bridge / pier bridge |
| `NB_HI_*` | Night bridge high-midband (below τ, above 0.65) |
| `MPL_LOW_*` | Move pass launch low-midband (0.5–0.65) |
| `DB_ROPE_*` | Dusk barge low-score rope |
| `NT_ROPE_*` / `NT_BLD_*` | Night tanker low-score rope (two) + building (two) |
| `DM_TAIL_*` | Dusk mooring upper-tail / non-packaged check |

## What to judge

**Not:** “Is the DINO box pixel-perfect?”

**Yes:** *Should this **proposal** be treated as **reliable / useful** for our USV camera trust system?* (Given water mask context and full proposal field.)

## Visuals (per `visuals/<review_id>/`)

| File | Meaning |
|------|---------|
| `selected_scored_panel.png` | The **scored** proposal + water tint (what the reliability head used). |
| `full_dino_overlay.png` | **All** Grounding DINO proposals on the bag frame (**re-inference**, cleanup ON). |
| `full_dino_plus_mask_overlay.png` | Full DINO on **water mask** tint — primary review view. |
| `selected_vs_full_side_by_side.png` | Selected panel \| full DINO+mask. |

`json/<review_id>.json` is a copy of the aligned record.

## Labels (`sheets/regime_review_label_sheet.csv`)

Use exactly one of:

1. `reliable_useful` — good candidate for trust / downstream use.
2. `ambiguous` — unclear from image + mask.
3. `not_reliable_or_not_useful` — should not be trusted for this system.
4. `proxy_label_mismatch_suspected` — box/scene ok but proxy or score seems wrong.
5. `skip_defer` — cannot judge (artifact issue, etc.).

**Confidence:** `1` low, `2` medium, `3` high.

## Interactive review (optional)

```bash
python3 scripts/run_manual_regime_review.py test/run_characterize_sixbag_active_20260419/manual_regime_review_packet
```

Keys: `1`–`5` label, `b` back, `h` help, `q` quit (saves). See script header.

# Manual adjudication packet (15 events) — v2 visuals

## What this is
Suppressed midband events for human judgment: compare **strong high-midband** vs **low-midband** controls.

## Visuals (use these)
For each `adjudication_id`, open folder **`visuals/<adjudication_id>/`**:

| File | Meaning |
|------|---------|
| `selected_scored_panel.png` | Single **scored** proposal + water tint (what the reliability head saw). |
| `full_dino_overlay.png` | **Full Grounding DINO proposal field** for that frame (all boxes, re-run on bag image). |
| `full_dino_plus_mask_overlay.png` | Full DINO boxes on **water-mask** tint — main view for overlap / shoreline reasoning. |
| `selected_vs_full_side_by_side.png` | Selected panel **\| ** full DINO+mask. |

`json/<id>.json` is the aligned record (one chosen proposal + context paths).

## Machine-readable list
- `selected_events/adjudication_candidates.json` / `.csv`

## Labels
Edit `sheets/adjudication_label_sheet.csv` (reviewer columns preserved on regenerate).

## Reviewer labels
- `plausible_latent_positive` — meaningful signal; possible over-suppression at packaged τ.
- `ambiguous`
- `likely_not_useful`

## Confidence
1 = low, 2 = medium, 3 = high.

## Order
Review **`visuals/NB_HI_*`** and **`DM_HI_01`**, **`DPG_HI_01`** with **full DINO+mask** first, then controls **`NT_LO_*`**, **`MPL_LO_*`**.

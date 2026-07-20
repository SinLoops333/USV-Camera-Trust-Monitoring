Per adjudication_id, folder visuals/<id>/ contains:
  selected_scored_panel.png — ONE scored proposal + mask (for reliability context only).
  full_dino_overlay.png — Grounding DINO proposals on the bag frame (re-inference; paired_stack proposal_cleanup applied when enabled).
  full_dino_plus_mask_overlay.png — same + Mask2Former water tint (spatial context).
  selected_vs_full_side_by_side.png — selected panel | full DINO+mask.
Use only visuals/<adjudication_id>/ (v2); a former flat panels/ folder is not part of the packet.

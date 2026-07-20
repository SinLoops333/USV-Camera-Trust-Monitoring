Inactive v3 six-bag benchmark — overlays / aligned samples
==========================================================

This bundle ships aligned scored-evidence panels (aligned_samples/) rather than
full DINO raw-proposal-field overlays. Each aligned JSON contains the bbox
crop, the full-frame reference, the selected proposal, and the v3 prob_reliable
for that proposal.

Sampled categories:
  top_<bag>        : two highest v3-scored proposals per bag
  suspicious_<cls> : v3-accepted (>=0.825) non-watercraft scene/clutter classes
                     (crane/antenna crane/antenna/rope/bridge/pier bridge/
                      building/person). These are the classes v3 over-scores
                     relative to their navigational usefulness.
  lowscore_<cls>   : lowest v3-scored watercraft-like proposals
                     (tugboat/sailboat/barge/ferry yacht/ship). v3 mostly sends
                     these below 0.825 — the inverse of what a reliability
                     head for useful-for-navigation objects should do.

These samples support summaries/notes.txt and summaries/aggregate_summary.json
and document the systemic over-permissive / inverted-class behavior found in
this inactive benchmark. They are NOT activation evidence.

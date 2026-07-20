# analysis/ — placeholder

Once you have (even partially) filled in
`../sheets/v3_failure_review_label_sheet.csv` via the GUI, you can run:

```bash
python3 scripts/analyze_v3_failure_review_labels.py \
  --packet test/run_v3_inactive_sixbag_benchmark_20260420/manual_v3_failure_review_gui_packet
```

…which will summarize labels by **stratum** (A..G), **proposal class**,
**bag**, and **issue tag**, and will produce CSVs here recording:

- likely false-positive clutter events (v3-accepted + `reviewer_trust_label ∈
  {not_useful, ambiguous}`);
- likely false-negative useful watercraft (`prob_reliable < 0.825` +
  `reviewer_trust_label ∈ {useful_clear, useful_degraded}`);
- `class_wrong_and_misleading` counts by class;
- issue-tag histograms (`likely_label_rule_problem`,
  `likely_feature_problem`, `likely_training_problem`, …).

**Do not** run this analyzer before any labels are written; its `--smoke`
mode exists only to validate the packet / CSV schema without writing.

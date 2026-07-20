# Experimental v3 — INACTIVE / quarantined

Graded soft labels (`useful_clear` … `not_useful`) and checkpoint:

- Spec: `configs/label_spec_reliability_v3.yaml` (`draft_inactive`)
- Checkpoint: `checkpoints/reliability_v3_inactive/checkpoint_best_pr_auc.pt`
- Characterization τ: **0.825** (offline / inactive eval only — **not** runtime τ)

**Status:** quarantined after six-bag evidence of systemic over-permissiveness (infrastructure/clutter accepted; watercraft under-scored).

Do **not** copy v3 into `configs/active_reliability_operating_point.json`. Active runtime remains v2 (τ ≈ 0.8823).

Evidence: `test/run_v3_inactive_sixbag_benchmark_20260420/`.

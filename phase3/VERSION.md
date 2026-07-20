# Version pin: Phase 3 — graded proxy labels v3 (INACTIVE)

This branch highlights the **v3 graded-label experiment**.

| Setting | Value |
|---------|--------|
| Label set | `data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1.jsonl` |
| Spec | `configs/label_spec_reliability_v3.yaml` (`draft_inactive`) |
| Checkpoint | `outputs/phase5_reliability/run_v3_enriched_v1_20260420/checkpoint_best_pr_auc.pt` |
| Characterization τ | 0.825 (offline / inactive eval only — **not** runtime τ) |
| Status | **Quarantined** — six-bag evidence shows over-permissive clutter acceptance |

**Active runtime remains v2** (τ ≈ 0.8823). Do not copy v3 into `configs/active_reliability_operating_point.json`.

Primary failure evidence: `test/run_v3_inactive_sixbag_benchmark_20260420/`.

# Active stack pin (main)

This repository’s **live** camera-reliability system:

| Setting | Value |
|---------|--------|
| Proposal | Grounding DINO |
| Context | Mask2Former |
| Labels | Proxy **v2.0** — `data/labels/reliability_proxy_v2_dino_mask2former.jsonl` |
| Checkpoint | `checkpoints/reliability_v2/checkpoint_best_pr_auc.pt` |
| Threshold τ | ≈ **0.8823** (`max_min_precision_recall`) |
| Cleanup | ON — `configs/paired_stack.yaml` |
| Pointer | `configs/active_reliability_operating_point.json` |

v3 graded labels are **inactive**. See `EXPERIMENTAL_V3_INACTIVE.md`.

Long-form status: `PROJECT_STATE.md`.

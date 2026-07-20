# USV Camera Trust Monitoring

Cross-modal **camera reliability** for Unmanned Surface Vehicles (USVs): score each detector proposal against water-segmentation context, then accept or reject it for navigation trust.

**Author:** [Mohamed Y Salem](https://github.com/SinLoops333)  
**Active stack:** Grounding DINO + Mask2Former + learned reliability head (proxy labels **v2.0**, τ ≈ **0.8823**)

---

## Why this exists

Maritime camera perception fails under glare, dusk, night, spray, and clutter. Raw detector confidence is not enough. This repository implements a **proposal-conditioned reliability layer**:

1. **Proposal branch** — Grounding DINO finds candidate objects  
2. **Context branch** — Mask2Former provides a water / scene mask  
3. **Reliability head** — a small MLP scores whether that proposal is useful for USV trust / navigation  
4. **Operating point** — a calibrated threshold τ decides accept vs reject  

The design is inspired by Feng et al. 2020 (*Leveraging Uncertainties for Deep Multi-Modal Object Detection*), adapted to a USV camera setting. It is an analogue (proxy labels, MC dropout on the head only), not a full reproduction.

---

## Active defaults (do not change casually)

| Setting | Value |
|---------|--------|
| Proposal | `IDEA-Research/grounding-dino-tiny` |
| Context | `facebook/mask2former-swin-tiny-ade-semantic` |
| Labels | Proxy **v2.0** — `data/labels/reliability_proxy_v2_dino_mask2former.jsonl` |
| Checkpoint | `checkpoints/reliability_v2/checkpoint_best_pr_auc.pt` |
| Threshold τ | ≈ **0.8823** (`max_min_precision_recall`) |
| Proposal cleanup | **ON** (`configs/paired_stack.yaml`) |
| Packaged pointer | `configs/active_reliability_operating_point.json` |

A graded-label **v3** experiment exists under `checkpoints/reliability_v3_inactive/` and is **quarantined** (over-permissive on bag eval). Do not activate it. Details: [`EXPERIMENTAL_V3_INACTIVE.md`](EXPERIMENTAL_V3_INACTIVE.md).

---

## Repository layout

```
.
├── README.md                 # You are here
├── ACTIVE_STACK.md           # Short pin of the live v2 operating point
├── EXPERIMENTAL_V3_INACTIVE.md
├── BRANCHES.md               # Other paper versions on sibling branches
├── PROJECT_STATE.md          # Current status / next step (read first for development)
├── AGENT_HANDOFF.md          # Settled decisions
│
├── configs/                  # Stack, labels, training, operating point
├── stack/                    # Cross-modal stack: adapters, alignment, fusion, schemas
├── training/                 # Reliability-head dataset + trainer + MC dropout
├── runtime/                  # Packaged runtime entry (no silent fallback)
├── scripts/                  # Bag eval, audits, review GUIs, benchmarks
├── launch/                   # ROS launch files (install into your ROS package)
│
├── data/labels/              # Proxy label JSONL (v1 / v2 / v3)
├── checkpoints/
│   ├── reliability_v2/       # Active PR-AUC checkpoint + run summaries
│   └── reliability_v3_inactive/
├── models/                   # Per-track infer helpers (weights not shipped)
├── requirements/             # pip / environment hints
│
├── docs/                     # Architecture, eval protocol, decisions, progress report
├── notes/                    # Bag / workspace inspection notes
├── experiments/              # One-off diagnostic experiments
├── test/                     # Evaluation evidence bundles (JSON/CSV; images omitted)
└── benchmark_summaries/      # Cross-track writeups
```

Large artifacts (bag frames, PNG overlays, YOLO/HF weights) are gitignored. Bags live locally (default corpus: `~/bags/usv/newbags_2021/`).

---

## Quick start

```bash
git clone https://github.com/SinLoops333/USV-Camera-Trust-Monitoring.git
cd USV-Camera-Trust-Monitoring
export PYTHONPATH=.

# Read before changing anything:
#   PROJECT_STATE.md
#   ACTIVE_STACK.md
#   docs/ARCHITECTURE_SPEC.md

# Offline / tooling (examples)
python3 -c "from stack.fusion.fusion_head import pair_to_feature_vector; print('ok')"

# ROS bag eval (requires ROS Noetic + bags + HF model downloads)
source /opt/ros/noetic/setup.bash
# Copy launch/*.launch into your ROS package launch/ folder, then e.g.:
#   ./scripts/run_phase3_bag_eval.sh ...
```

Install Python deps from hints in [`requirements/`](requirements/). Detector and segmenter weights download on first use via Hugging Face.

---

## How the pieces connect

```
Camera image / rosbag
        │
        ▼
┌───────────────────┐     ┌────────────────────┐
│ Grounding DINO    │     │ Mask2Former        │
│ (proposals)       │     │ (water context)    │
└─────────┬─────────┘     └──────────┬─────────┘
          │     align ROI + features │
          └────────────┬─────────────┘
                       ▼
              Reliability MLP
                       │
                       ▼
              score ≥ τ ?  →  accept / reject for trust
```

Code entry points:

- Stack wiring: `configs/paired_stack.yaml`, package `stack/`  
- Training: `training/train_reliability.py`  
- Runtime: `runtime/packaged_reliability_entry.py`  
- Eval protocol: `docs/EVAL_PROTOCOL.md`

---

## Other versions (branches)

`main` is **only** the current reliability stack. Historical paper versions live on separate branches:

| Branch | Contents |
|--------|----------|
| [`phase2-heuristic-trust`](https://github.com/SinLoops333/USV-Camera-Trust-Monitoring/tree/phase2-heuristic-trust) | Earlier heuristic trust / profile system |
| [`phase3-v2-reliability`](https://github.com/SinLoops333/USV-Camera-Trust-Monitoring/tree/phase3-v2-reliability) | Snapshot of the active v2 stack |
| [`phase3-v3-graded-labels`](https://github.com/SinLoops333/USV-Camera-Trust-Monitoring/tree/phase3-v3-graded-labels) | Inactive v3 graded-label experiment |

See [`BRANCHES.md`](BRANCHES.md).

---

## Citation / paper

Draft sections and evidence for the maritime camera-trust paper live under `docs/` (including `docs/PROGRESS_REPORT.md`). Prefer citing the active v2 operating point above when describing the current system.

---

## License

[MIT](LICENSE) © Mohamed Y Salem

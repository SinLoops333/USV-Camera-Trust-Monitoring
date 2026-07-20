# USV Camera Trust Monitoring

Research code for a **camera-side trust / reliability system** on an Unmanned Surface Vehicle (USV), developed for the paper on maritime camera trust monitoring and cross-modal reliability estimation.

**Author:** Mohamed Y Salem ([@SinLoops333](https://github.com/SinLoops333))

---

## What this repository is

ROS Noetic camera perception trust for USV navigation:

1. **Phase 2 — heuristic trust** (`phase2/`): water segmentation + detection metrics, profile-based trust curves, ML trust, alarms, and safety policy. Paper narrative baseline.
2. **Phase 3 — learned reliability** (`phase3/`): Grounding DINO proposals + Mask2Former water context + a learned reliability head that accepts or rejects detections for navigation trust.

Phase 3 is **structurally inspired by** Feng et al. 2020 (*Leveraging Uncertainties for Deep Multi-Modal Object Detection*), but is a **USV camera-trust analogue** (proxy labels, MC dropout on the reliability head only) — not a full paper reproduction.

---

## Branch map (project versions)

| Branch | Version | Status | Contents |
|--------|---------|--------|----------|
| **`main`** | Overview + current Phase 3 (v2 active) | **Default** | Full tree: Phase 2 reference + Phase 3 active baseline |
| **`phase2-heuristic-trust`** | Phase 2 only | Frozen baseline | Heuristic trust pipeline + paper section drafts |
| **`phase3-v2-reliability`** | Phase 3 / proxy labels **v2.0** | **Active / production-style** | DINO + Mask2Former + PR-AUC reliability head, τ ≈ 0.8823 |
| **`phase3-v3-graded-labels`** | Phase 3 / graded proxy **v3** | **Inactive / quarantined** | Soft usefulness labels + v3 model; over-permissive on bags — do not activate |

Clone a specific version:

```bash
git clone -b phase3-v2-reliability https://github.com/SinLoops333/USV-Camera-Trust-Monitoring.git
```

---

## Active Phase 3 defaults (on `main` and `phase3-v2-reliability`)

| Item | Value |
|------|--------|
| Proposal | Grounding DINO (`IDEA-Research/grounding-dino-tiny`) |
| Context | Mask2Former (`facebook/mask2former-swin-tiny-ade-semantic`) |
| Labels | Proxy **v2.0** |
| Checkpoint | `phase3/outputs/phase5_reliability/run_interactfeat_v20_20260416/checkpoint_best_pr_auc.pt` |
| Decision threshold τ | ≈ **0.8823** (`max_min_precision_recall`) |
| Proposal cleanup | **ON** |

v3 remains inactive. See `phase3/PROJECT_STATE.md` and `phase3/AGENT_HANDOFF.md`.

---

## Repository layout

```
.
├── README.md                 # This file
├── BRANCHES.md               # Detailed version / branch guide
├── LICENSE
├── phase2/                   # Heuristic trust (paper Stage 1–3 narrative)
│   ├── nodes/ lib/ offline/ experiments/ plotting/
│   ├── paper_sections/       # Draft LaTeX sections for the paper
│   ├── PROJECT_HANDOFF.md
│   └── WaterSegNets/         # Segmentation code only (weights not shipped)
├── phase3/                   # Learned reliability (active research stack)
│   ├── configs/ paired/ training/ runtime/ scripts/ docs/
│   ├── data/labels/          # Proxy label JSONL (v1/v2/v3)
│   ├── outputs/phase5_reliability/  # Small checkpoints + run summaries
│   └── test/                 # Eval evidence (summaries/JSON; large PNGs omitted)
└── ros_launch/               # Camera-related ROS launch files
```

Large artifacts (bag frames, overlays, YOLO/HF weights, full WaterSeg datasets) are **not** in git. See `.gitignore`.

---

## Quick start (Phase 3)

```bash
cd phase3
export PYTHONPATH=.
# Read state first:
#   PROJECT_STATE.md  AGENT_HANDOFF.md  docs/ARCHITECTURE_SPEC.md

# Example: validate label tooling / offline scripts (ROS Noetic for bag eval)
source /opt/ros/noetic/setup.bash
```

Bag eval and training assume your local bag corpus and model downloads (documented under `phase3/docs/` and `phase3/reference_notes/`).

---

## Paper alignment

- **Phase 2 sections:** `phase2/paper_sections/` — trust framework, alarms, profiles, multivariate diagnostic, etc.
- **Phase 3 evidence:** `phase3/docs/`, six-bag characterize bundles under `phase3/test/`, progress report `phase3/PROJECT_PROGRESS_REPORT_FOR_PRESENTATION.txt`.

---

## License

See [LICENSE](LICENSE).

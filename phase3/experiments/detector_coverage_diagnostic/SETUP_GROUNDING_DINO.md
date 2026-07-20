# Supplemental detector setup — Grounding DINO (HF)

**Role:** Offline diagnostic only. **Not** wired into `paired/adapters` or Phase 5 training.

## Environment (this machine)

- Python 3.8, **PyTorch 2.4.1+cu121** with CUDA available.
- **transformers 4.46.3** — provides `GroundingDinoProcessor` and `GroundingDinoForObjectDetection`.

No extra `groundingdino` Git checkout was required; the Hugging Face implementation was sufficient.

## Model

- Default: `IDEA-Research/grounding-dino-tiny` (downloaded on first run via `from_pretrained`).
- Thresholds and prompt live in `config.yaml` (`box_threshold`, `text_threshold`, `text_prompt`).

## Wrapper

- `grounding_dino_offline.py` — class `GroundingDinoSupplementalDetector` with `predict_frame_bgr(...)` returning `ProposalBranchOutput`.
- Text labels from the model are stored in `class_name`; `class_id` is a **deterministic hash** of the label string (experiment-only, not COCO).

## Why not “full” Grounding DINO repo?

The **IDE-Research** reference implementation is heavier to vendor and duplicate HF weights. Here, **Transformers** gives a practical, reproducible local path that answers the coverage question without forking the main pipeline.

## If HF fails elsewhere

Fallbacks (in order of practicality): install matching `torch` + `transformers` with CUDA; use **CPU** (slow); or swap to another open-vocab detector (e.g. OWL-ViT) in a new wrapper class with the same JSON output contract.

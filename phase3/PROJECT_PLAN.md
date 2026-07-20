# Phase 3 project plan (benchmark only)

## Scope (explicit non-goals)

- No multimodal fusion, no trust metric redesign, no proposal/context branch wiring.
- No pairing detectors with segmenters in one pipeline.
- No manual labeling or ground-truth scoring.
- No deleting or overwriting files in the legacy `camera/` tree.

## Goals

1. **Catalog** old resources and bag/image topics with evidence from the filesystem.
2. **Extract** one shared frame corpus from `newbags_2021` with timestamps and metadata.
3. **Stand up five independent tracks**: legacy WaterSeg (LinkNet), YOLO11, YOLO26, SegFormer, Mask2Former.
4. **Run** each runnable track on the same frames; log latency, stability proxies, and qualitative overlays.
5. **Summarize** what worked, what failed, and what is plausible for the next architecture phase.

## Execution order (locked)

1. Inspect old workspace + bags → `reference_notes/OLD_WORKSPACE_INSPECTION.md`.
2. Create this tree under `camera_phase3_restart/`.
3. Shared extraction pipeline → `scripts/extract_frames.py` + manifest.
4. Model setup order: **legacy segmenter → YOLO11 → YOLO26 → SegFormer → Mask2Former**.
5. Independent inference on shared frames.
6. Overlays + logs + `summaries/BENCHMARK_REPORT.md`.

## First-pass frame subset

Full bags are multi‑GB and 50–140 s each. The default config uses a **stride** and **per-bag cap** so a first benchmark pass finishes quickly while keeping the same code path as a “full extract” run. Adjust `stride`, `max_frames_per_bag`, and `bags` in `configs/extraction.yaml`.

## Success criteria

- Folder exists and is self-contained aside from read-only references to legacy code and bags.
- Inspection note explains topics and bag relevance with `rosbag`-backed facts.
- Every track has `SETUP.md` + `infer.py` (or documented failure).
- Every **working** track produces metrics JSON + sample overlays on the **same** manifest.

## Risks / honesty

- Pretrained SegFormer / Mask2Former are **not** trained on maritime scenes; outputs are for **engineering characterization**, not semantic correctness.
- Ultralytics model names evolve; YOLO26 may require a newer `ultralytics` than ships with an older workspace — failures are logged, not hidden.

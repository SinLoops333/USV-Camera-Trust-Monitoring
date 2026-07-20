#!/usr/bin/env python3
"""
Stage 2 master experiment orchestrator.

Runs all Stage 2 experiments from the post-Phase-8 roadmap in the correct
order, recording each run ID for downstream analysis.

Prerequisites:
    - Stage 1 fixes applied (broken profiles removed, state throttling, defaults aligned)
    - source ~/catkin_ws/devel/setup.bash
    - Bags accessible at paths defined in bag_suites.yaml

Usage:
    # Dry-run all experiments (checks bag availability, no execution)
    ./run_stage2.py --dry-run

    # Run everything (takes several hours at 3x playback)
    ./run_stage2.py

    # Run only specific experiments
    ./run_stage2.py --only regression perturbation

    # Skip optional experiments
    ./run_stage2.py --skip adaptation

    # Resume from a specific experiment (skips earlier ones)
    ./run_stage2.py --resume ablation_persistence

Output:
    experiments/stage2_manifest.json -- maps experiment names to run IDs
"""

import argparse
import json
import os
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(SCRIPT_DIR, "run_bag_suite.py")
EXPERIMENTS_DIR = os.path.join(SCRIPT_DIR, "experiments")
MANIFEST_PATH = os.path.join(SCRIPT_DIR, "experiments", "stage2_manifest.json")

EXPERIMENTS = [
    {
        "name": "regression",
        "description": "Exp 2.1: Post-fix full regression baseline",
        "suite": "full_regression",
        "tag": "stage2_regression",
        "priority": "MUST",
    },
    {
        "name": "perturbation",
        "description": "Exp 2.2a: Single-phenomenon perturbation sweep",
        "suite": "phase4_perturbation",
        "tag": "stage2_perturbation",
        "priority": "MUST",
    },
    {
        "name": "compound",
        "description": "Exp 2.2b: Compound perturbation sweep",
        "suite": "phase4_compound",
        "tag": "stage2_compound",
        "priority": "MUST",
    },
    {
        "name": "ablation_baseline",
        "description": "Exp 2.4-2.6 shared baseline: representative bags, default config",
        "suite": "ablation_representative",
        "tag": "stage2_ablation_baseline",
        "priority": "HIGH",
    },
    {
        "name": "ablation_conf_fusion",
        "description": "Exp 2.4: Ablation -- disable confidence-aware fusion",
        "suite": "ablation_no_conf_fusion",
        "tag": "stage2_abl_no_conf_fusion",
        "priority": "HIGH",
    },
    {
        "name": "ablation_persistence",
        "description": "Exp 2.5: Ablation -- disable alarm persistence",
        "suite": "ablation_no_persistence",
        "tag": "stage2_abl_no_persistence",
        "priority": "HIGH",
    },
    {
        "name": "ablation_weights",
        "description": "Exp 2.6: Ablation -- uniform metric weights",
        "suite": "ablation_uniform_weights",
        "tag": "stage2_abl_uniform_weights",
        "priority": "MEDIUM",
    },
    {
        "name": "adaptation",
        "description": "Exp 2.8: Online adaptation test (learn_enabled=true)",
        "suite": "adaptation_test",
        "tag": "stage2_adaptation",
        "priority": "OPTIONAL",
    },
]

ALL_NAMES = [e["name"] for e in EXPERIMENTS]


def _load_manifest():
    if os.path.isfile(MANIFEST_PATH):
        with open(MANIFEST_PATH) as f:
            return json.load(f)
    return {}


def _save_manifest(manifest):
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


def _run_suite(suite, tag, dry_run=False):
    cmd = [sys.executable, RUNNER, "run", suite, "--tag", tag,
           "--experiments-dir", EXPERIMENTS_DIR]
    if dry_run:
        cmd.append("--dry-run")

    print(f"\n{'='*70}")
    print(f"  COMMAND: {' '.join(cmd)}")
    print(f"{'='*70}\n")

    proc = subprocess.run(cmd, text=True)

    if proc.returncode != 0:
        print(f"\nWARNING: Suite '{suite}' exited with code {proc.returncode}")
        return None

    if dry_run:
        return "DRY_RUN"

    # Extract run_id from the experiments directory (most recent matching tag)
    candidates = []
    if os.path.isdir(EXPERIMENTS_DIR):
        for d in os.listdir(EXPERIMENTS_DIR):
            if tag in d:
                full = os.path.join(EXPERIMENTS_DIR, d)
                if os.path.isdir(full):
                    candidates.append((os.path.getmtime(full), d))
    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2 master experiment orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Dry-run all experiments (no execution)")
    parser.add_argument("--only", nargs="+", choices=ALL_NAMES, default=None,
                        help="Run only these experiments")
    parser.add_argument("--skip", nargs="+", choices=ALL_NAMES, default=None,
                        help="Skip these experiments")
    parser.add_argument("--resume", choices=ALL_NAMES, default=None,
                        help="Resume from this experiment (skip earlier ones)")
    args = parser.parse_args()

    skip_set = set(args.skip or [])
    only_set = set(args.only) if args.only else None
    resume_reached = args.resume is None

    manifest = _load_manifest()
    t0 = time.time()

    print("=" * 70)
    print("  STAGE 2: VALIDATION AND EXPERIMENT SUITE")
    print("=" * 70)
    print(f"  Experiments dir: {EXPERIMENTS_DIR}")
    print(f"  Manifest: {MANIFEST_PATH}")
    print(f"  Mode: {'DRY RUN' if args.dry_run else 'LIVE'}")
    print()

    for exp in EXPERIMENTS:
        name = exp["name"]

        if not resume_reached:
            if name == args.resume:
                resume_reached = True
            else:
                print(f"  [SKIP-RESUME] {name}: {exp['description']}")
                continue

        if name in skip_set:
            print(f"  [SKIP] {name}: {exp['description']}")
            continue

        if only_set and name not in only_set:
            print(f"  [SKIP-FILTER] {name}: {exp['description']}")
            continue

        print(f"\n{'#'*70}")
        print(f"  [{exp['priority']}] {exp['description']}")
        print(f"  Suite: {exp['suite']}  Tag: {exp['tag']}")
        print(f"{'#'*70}")

        run_id = _run_suite(exp["suite"], exp["tag"], dry_run=args.dry_run)

        if run_id and run_id != "DRY_RUN":
            manifest[name] = {
                "run_id": run_id,
                "suite": exp["suite"],
                "tag": exp["tag"],
                "priority": exp["priority"],
            }
            _save_manifest(manifest)
            print(f"\n  >> Recorded: {name} -> {run_id}")
        elif run_id == "DRY_RUN":
            print(f"\n  >> Dry-run complete for {name}")
        else:
            print(f"\n  >> WARNING: No run_id captured for {name}")

    elapsed = time.time() - t0

    print(f"\n{'='*70}")
    print(f"  STAGE 2 {'DRY RUN ' if args.dry_run else ''}COMPLETE")
    print(f"  Total wall time: {elapsed/60:.1f} min")
    print(f"  Manifest: {MANIFEST_PATH}")
    print(f"{'='*70}")

    if manifest:
        print("\n  Run IDs:")
        for name, info in sorted(manifest.items()):
            print(f"    {name:30s} -> {info['run_id']}")

    print(f"\n  Next step: ./analyze_stage2.py")


if __name__ == "__main__":
    main()

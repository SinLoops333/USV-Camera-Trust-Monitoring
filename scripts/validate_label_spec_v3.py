#!/usr/bin/env python3
"""Read-only schema sanity check for configs/label_spec_reliability_v3.yaml.

This script does NOT generate labels, train, or touch any active artifact.
It only:
  - parses the YAML,
  - asserts required top-level keys exist,
  - prints a short summary of the taxonomy, class groups, and rules,
  - exits non-zero when required keys are missing.

Usage:
    python scripts/validate_label_spec_v3.py \
        [--spec configs/label_spec_reliability_v3.yaml]
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import yaml


REQUIRED_TOP_LEVEL_KEYS = [
    "reliability_label_spec_version",
    "status",
    "active",
    "generator_support",
    "description",
    "compatibility",
    "target_taxonomy",
    "scene_tiers",
    "class_groups",
    "inputs",
    "rule_thresholds",
    "rule_order",
    "rules",
    "hard_negative_safeguards",
    "sample_weights",
    "runtime_compatibility",
    "immutability",
    "provenance",
]

REQUIRED_TAXONOMY_LEVELS = [
    "useful_clear",
    "useful_degraded",
    "ambiguous",
    "not_useful",
]


def _fail(msg: str) -> None:
    print(f"[validate_label_spec_v3] FAIL: {msg}", file=sys.stderr)


def _ok(msg: str) -> None:
    print(f"[validate_label_spec_v3] ok: {msg}")


def validate(spec_path: str) -> int:
    if not os.path.isfile(spec_path):
        _fail(f"spec not found: {spec_path}")
        return 2

    with open(spec_path, "r", encoding="utf-8") as fh:
        spec: Any = yaml.safe_load(fh)

    if not isinstance(spec, dict):
        _fail("top-level YAML is not a mapping")
        return 2

    errors = 0

    missing = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in spec]
    if missing:
        _fail(f"missing top-level keys: {missing}")
        errors += 1
    else:
        _ok(f"all {len(REQUIRED_TOP_LEVEL_KEYS)} top-level keys present")

    if spec.get("active") is True:
        _fail("spec has active: true — v3 is a DRAFT and must stay inactive")
        errors += 1
    else:
        _ok("active is not true (draft/inactive as expected)")

    if str(spec.get("status", "")).lower() != "draft_inactive":
        _fail(f"status should be 'draft_inactive', got {spec.get('status')!r}")
        errors += 1
    else:
        _ok("status is draft_inactive")

    taxonomy = spec.get("target_taxonomy", {}) or {}
    levels = (taxonomy.get("levels") or {}) if isinstance(taxonomy, dict) else {}
    missing_levels = [lv for lv in REQUIRED_TAXONOMY_LEVELS if lv not in levels]
    if missing_levels:
        _fail(f"target_taxonomy.levels missing: {missing_levels}")
        errors += 1
    else:
        _ok(f"target taxonomy has all {len(REQUIRED_TAXONOMY_LEVELS)} levels")

    rule_order = spec.get("rule_order", []) or []
    rules = spec.get("rules", {}) or {}
    missing_rule_defs = [r for r in rule_order if r not in rules]
    if missing_rule_defs:
        _fail(f"rule_order references undefined rules: {missing_rule_defs}")
        errors += 1
    else:
        _ok(f"{len(rule_order)} rules in rule_order, all defined")

    print()
    print("== v3 draft spec summary ==")
    print(f"  version         : {spec.get('reliability_label_spec_version')}")
    print(f"  status          : {spec.get('status')}")
    print(f"  active          : {spec.get('active')}")
    print(f"  generator       : {spec.get('generator_name')} "
          f"(support={spec.get('generator_support')})")
    print(f"  taxonomy levels : {list(levels.keys())}")
    print(f"  scene tiers     : {list((spec.get('scene_tiers') or {}).keys())}")
    print(f"  class groups    : {list((spec.get('class_groups') or {}).keys())}")
    print(f"  rule_order (n)  : {len(rule_order)}")
    print(f"  lit refs (n)    : "
          f"{len((spec.get('provenance') or {}).get('literature_refs') or [])}")
    print()

    if errors:
        _fail(f"validation failed with {errors} error(s)")
        return 1

    _ok("v3 draft spec is schema-valid")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    default_spec = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "configs",
        "label_spec_reliability_v3.yaml",
    )
    ap.add_argument("--spec", default=default_spec,
                    help="path to label_spec_reliability_v3.yaml")
    args = ap.parse_args()
    return validate(args.spec)


if __name__ == "__main__":
    sys.exit(main())

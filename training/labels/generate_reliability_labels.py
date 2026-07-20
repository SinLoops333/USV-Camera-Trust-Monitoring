#!/usr/bin/env python3
"""
Generate VERSIONED proxy reliability labels from proposal_paired_manifest rows.

This script is the ONLY supported entry point for reliability supervision labels in Phase 5.
It does not load the neural model. Outputs are explicit artifacts under data/labels/.

NOT GROUND TRUTH — proxy rules documented in configs/label_spec_reliability_v*.yaml

Supported spec versions:
  - 1.x  (legacy)
  - 2.x  (CURRENT ACTIVE: reliability_proxy_v2_dino_mask2former.jsonl)
  - 3.0-draft  (INACTIVE: configs/label_spec_reliability_v3.yaml)
      * graded/soft target in [0,1]
      * class-conditioned first-match rules
      * reserved cross-modal fields honored via missing_field_policy
      * generator emits the spec's target_level + target_value; no JSONL is
        written unless an explicit --out_jsonl is provided, and by project
        convention v3 output must use a NEW filename (data/labels/
        reliability_proxy_v3_*.jsonl) — never overwrite v2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import yaml

from training.config_utils import load_yaml_path, merge_paired_stack_paths, resolve_under


# =============================================================================
# v1 / v2 dispatch (legacy behavior; DO NOT CHANGE)
# =============================================================================

def _tier_for_bag(bag_id: str, nominal: Set[str], degraded: Set[str]) -> str:
    if bag_id in nominal:
        return "nominal"
    if bag_id in degraded:
        return "degraded"
    return "unknown"


def assign_proxy_label(row: Dict[str, Any], spec: Dict[str, Any]) -> Tuple[int, float, List[str], str]:
    """
    v1/v2 entry point. Returns: y_reliable (0/1), sample_weight, rules_fired (ordered), bag_tier.
    v3 callers should use assign_proxy_label_v3() directly; it returns a richer record.
    """
    ver = str(spec.get("reliability_label_spec_version", "1.0"))
    if ver.startswith("2."):
        return _assign_proxy_label_v2(row, spec)
    return _assign_proxy_label_v1(row, spec)


def _assign_proxy_label_v1(row: Dict[str, Any], spec: Dict[str, Any]) -> Tuple[int, float, List[str], str]:
    rules_cfg = spec["rules"]
    tiers = spec["bag_tiers"]
    nominal = set(tiers.get("nominal") or [])
    degraded = set(tiers.get("degraded") or [])
    bag = row["bag_id"]
    tier = _tier_for_bag(bag, nominal, degraded)

    score = float(row["score"])
    iou = float(row["iou_water_mask_box"])
    wf = float(row["water_frac_inside_box"])

    w_pos = float(rules_cfg["positive_sample_weight"])
    w_neg = float(rules_cfg["negative_sample_weight"])
    w_amb = float(rules_cfg["ambiguous_sample_weight"])

    fired: List[str] = []

    if score < float(rules_cfg["hard_unreliable_score_lt"]):
        fired.append("R1_hard_low_score")
        return 0, w_neg, fired, tier
    if iou < float(rules_cfg["hard_unreliable_iou_lt"]) and wf < float(rules_cfg["hard_unreliable_water_frac_lt"]):
        fired.append("R2_hard_low_iou_and_water")
        return 0, w_neg, fired, tier

    if (
        score >= float(rules_cfg["reliable_score_gte"])
        and iou >= float(rules_cfg["reliable_iou_gte"])
        and wf >= float(rules_cfg["reliable_water_frac_gte"])
    ):
        fired.append("R3_high_consistency")
        return 1, w_pos, fired, tier

    if tier == "degraded":
        if score < float(rules_cfg["degraded_unreliable_score_lt"]) and iou < float(rules_cfg["degraded_unreliable_iou_lt"]):
            fired.append("R4_degraded_weak_pair")
            return 0, w_neg, fired, tier

    if iou >= float(rules_cfg["ambiguous_lean_reliable_iou_gte"]) and score >= float(
        rules_cfg["ambiguous_lean_reliable_score_gte"]
    ):
        fired.append("R5_ambiguous_lean_reliable")
        return 1, w_amb, fired, tier

    fired.append("R6_ambiguous_lean_unreliable")
    return 0, w_amb, fired, tier


def _assign_proxy_label_v2(row: Dict[str, Any], spec: Dict[str, Any]) -> Tuple[int, float, List[str], str]:
    """v2.0: thresholds aligned to low-IoU YOLO+waterseg pairs; adds R7_nominal_moderate."""
    rules_cfg = spec["rules"]
    tiers = spec["bag_tiers"]
    nominal = set(tiers.get("nominal") or [])
    degraded = set(tiers.get("degraded") or [])
    bag = row["bag_id"]
    tier = _tier_for_bag(bag, nominal, degraded)

    score = float(row["score"])
    iou = float(row["iou_water_mask_box"])
    wf = float(row["water_frac_inside_box"])

    w_pos = float(rules_cfg["positive_sample_weight"])
    w_neg = float(rules_cfg["negative_sample_weight"])
    w_amb = float(rules_cfg["ambiguous_sample_weight"])
    w_mod = float(rules_cfg["nominal_moderate_weight"])

    rel_iou = float(rules_cfg["reliable_iou_gte"])

    fired: List[str] = []

    if score < float(rules_cfg["hard_unreliable_score_lt"]):
        fired.append("R1_hard_low_score")
        return 0, w_neg, fired, tier
    if iou < float(rules_cfg["hard_unreliable_iou_lt"]) and wf < float(rules_cfg["hard_unreliable_water_frac_lt"]):
        fired.append("R2_hard_low_iou_and_water")
        return 0, w_neg, fired, tier

    if (
        score >= float(rules_cfg["reliable_score_gte"])
        and iou >= rel_iou
        and wf >= float(rules_cfg["reliable_water_frac_gte"])
    ):
        fired.append("R3_high_consistency")
        return 1, w_pos, fired, tier

    if tier == "degraded":
        if score < float(rules_cfg["degraded_unreliable_score_lt"]) and iou < float(rules_cfg["degraded_unreliable_iou_lt"]):
            fired.append("R4_degraded_weak_pair")
            return 0, w_neg, fired, tier

    if tier == "nominal":
        if (
            score >= float(rules_cfg["nominal_moderate_reliable_score_gte"])
            and wf >= float(rules_cfg["nominal_moderate_reliable_water_frac_gte"])
            and iou >= float(rules_cfg["nominal_moderate_reliable_iou_gte"])
            and iou < rel_iou
        ):
            fired.append("R7_nominal_moderate")
            return 1, w_mod, fired, tier

    if iou >= float(rules_cfg["ambiguous_lean_reliable_iou_gte"]) and score >= float(
        rules_cfg["ambiguous_lean_reliable_score_gte"]
    ):
        fired.append("R5_ambiguous_lean_reliable")
        return 1, w_amb, fired, tier

    fired.append("R6_ambiguous_lean_unreliable")
    return 0, w_amb, fired, tier


# =============================================================================
# v3 dispatch (INACTIVE spec path; no JSONL written unless --out_jsonl given)
# =============================================================================
#
# The v3 spec (configs/label_spec_reliability_v3.yaml) uses first-match,
# class-conditioned rules with graded/soft target values. This implementation:
#
#   - computes class_group from proposal_class_name (v3 class_groups block,
#     case-insensitive, whitespace-stripped, unknown -> generic_other);
#   - computes scene_tier from bag_id (v3 scene_tiers block, unseen ->
#     unknown_bag_policy, usually 'nominal');
#   - evaluates rule clauses against the row using a small condition
#     vocabulary that maps 1:1 to the clauses that appear in the v3 spec
#     today (no DSL; if a future v3 rule introduces a new clause, extend
#     _eval_v3_clause and fail loudly on unknown keys);
#   - honors missing_field_policy: absent RESERVED fields -> the clause is
#     SKIPPED (logged as missing_field) rather than invented; disjunctions
#     (and_any_*) survive as long as at least one branch can evaluate true;
#     conjunctions that require a missing field are treated as unknown
#     (rule does not fire on that missing branch alone);
#   - never invents missing REQUIRED fields; instead returns a diagnostic
#     so the caller can decide whether to fail dry-run.
#
# The spec's first-match order is read from spec["rule_order"].

V3_SENTINEL_MISSING = object()

_V3_RESERVED_FIELDS: Tuple[str, ...] = (
    "class_overlap_bucket",
    "agreement_bucket",
    "cross_modal_consistency_score",
    "cross_modal_uncertainty_score",
    "event_instability_score",
    "primary_diagnostic_category",
    "diagnostic_flags",
    "useful_degraded_scene",
    "cross_modal_conflict",
    "thin_structure_low_iou_expected",
    "proxy_semantics_gap_candidate",
    "nearest_manifest_distance",
)


def _normalize_class_name(name: Any) -> str:
    if name is None:
        return ""
    return str(name).strip().lower()


def _class_group_for_v3(class_name: Any, spec: Dict[str, Any]) -> str:
    """Map proposal_class_name -> class group using spec.class_groups.

    Case-insensitive, whitespace-stripped per spec. Unknown -> generic_other
    (per unknown_class_policy). generic_other membership list is allowed to
    be empty — in that case any class that does not match another group
    falls through to generic_other.
    """
    groups = spec.get("class_groups") or {}
    matching_cfg = groups.get("matching") or {}
    case_ins = bool(matching_cfg.get("case_insensitive", True))
    strip_ws = bool(matching_cfg.get("strip_whitespace", True))

    if class_name is None:
        raw = ""
    else:
        raw = str(class_name)
    probe = raw.strip() if strip_ws else raw
    if case_ins:
        probe = probe.lower()

    for group_name, members in groups.items():
        if group_name in ("unknown_class_policy", "matching"):
            continue
        if not isinstance(members, list):
            continue
        for m in members:
            cand = str(m)
            cand_p = cand.strip() if strip_ws else cand
            if case_ins:
                cand_p = cand_p.lower()
            if probe == cand_p:
                return group_name

    policy = str(groups.get("unknown_class_policy", "map_to_generic_other"))
    if policy == "map_to_generic_other":
        return "generic_other"
    return "generic_other"


def _scene_tier_for_v3(bag_id: Any, spec: Dict[str, Any]) -> str:
    """Map bag_id -> scene_tier using spec.scene_tiers."""
    tiers = spec.get("scene_tiers") or {}
    unknown_policy = str(tiers.get("unknown_bag_policy", "nominal"))
    for tier_name, members in tiers.items():
        if tier_name in ("unknown_bag_policy", "notes"):
            continue
        if not isinstance(members, list):
            continue
        if bag_id in members:
            return tier_name
    return unknown_policy


def _get_numeric_signal(row: Dict[str, Any], key: str, default: Any = V3_SENTINEL_MISSING) -> Any:
    """Return float(row[key]) if present and numeric, else default.

    Treats NaN as MISSING (default). Never invents a value.
    """
    if key not in row:
        return default
    raw = row[key]
    if raw is None:
        return default
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return default
    if math.isnan(v):
        return default
    return v


def _get_string_signal(row: Dict[str, Any], key: str, default: Any = V3_SENTINEL_MISSING) -> Any:
    if key not in row:
        return default
    raw = row[key]
    if raw is None:
        return default
    return str(raw)


def _get_bool_signal(row: Dict[str, Any], key: str, default: Any = V3_SENTINEL_MISSING) -> Any:
    if key not in row:
        return default
    raw = row[key]
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    s = str(raw).strip().lower()
    if s in ("true", "t", "yes", "y", "1"):
        return True
    if s in ("false", "f", "no", "n", "0"):
        return False
    if "cross_modal_conflict" in s:
        # e.g. diagnostic_flags string containing the token
        return True
    return default


def _resolve_threshold(val: Any, thresholds: Dict[str, Any]) -> Any:
    """If val is a string matching a threshold key, resolve; else return as-is."""
    if isinstance(val, str) and val in thresholds:
        return thresholds[val]
    return val


# Condition-key vocabulary used by v3 spec clauses. Values of the keys are
# looked up in `row` using the getter below; thresholds are resolved via
# rule_thresholds. UNKNOWN (missing reserved field) makes that clause skip.
#
#   comparator_key suffix conventions:
#     *_gte  : >=   *_lt : <   *_eq : ==
#
_V3_CLAUSE_SPEC: Dict[str, Tuple[str, str, str]] = {
    # clause_key: (row_field, getter, comparator)
    "score_gte": ("score", "num", "gte"),
    "score_lt":  ("score", "num", "lt"),
    "iou_gte":   ("iou_water_mask_box", "num", "gte"),
    "iou_lt":    ("iou_water_mask_box", "num", "lt"),
    "water_frac_gte": ("water_frac_inside_box", "num", "gte"),
    "water_frac_lt":  ("water_frac_inside_box", "num", "lt"),
    "frame_water_area_frac_gte": ("frame_water_area_frac", "num", "gte"),
    "frame_water_area_frac_lt":  ("frame_water_area_frac", "num", "lt"),
    "box_area_frac_gte": ("box_area_frac_of_frame", "num", "gte"),
    "cross_modal_consistency_gte": ("cross_modal_consistency_score", "num_reserved", "gte"),
    "cross_modal_consistency_lt":  ("cross_modal_consistency_score", "num_reserved", "lt"),
    "cross_modal_conflict_eq":     ("cross_modal_conflict", "bool_reserved_with_diag_flag_fallback", "eq"),
    "primary_diagnostic_category_eq": ("primary_diagnostic_category", "str_reserved", "eq"),
    "class_overlap_bucket_eq":     ("class_overlap_bucket", "str_reserved", "eq"),
    # class/scene tier clauses are evaluated specially (not per-row):
    "class_group_in":  ("__class_group__", "special", "in"),
    "scene_tier_in":   ("__scene_tier__", "special", "in"),
    # default catchall
    "default_catchall": ("__default__", "special", "eq_true"),
}


def _eval_atomic_clause(
    key: str,
    val: Any,
    row: Dict[str, Any],
    class_group: str,
    scene_tier: str,
    thresholds: Dict[str, Any],
    missing_fields: List[str],
) -> Optional[bool]:
    """Evaluate a single clause.

    Returns True / False / None (None = skipped because a reserved field was
    missing; the caller must combine Nones per the logical operator in use).
    """
    if key == "default_catchall":
        return bool(val)

    # Strip syntactic conjunction prefixes used in the v3 spec:
    # 'and_water_frac_lt' -> 'water_frac_lt', 'and_class_group_in' ->
    # 'class_group_in', 'and_any_water_frac_lt' -> 'water_frac_lt', etc.
    # These prefixes are readability markers; the evaluator conjoins them
    # with the surrounding clauses in the containing block anyway.
    norm_key = key
    for prefix in ("and_any_", "and_", "or_"):
        if norm_key.startswith(prefix):
            norm_key = norm_key[len(prefix):]
            break

    if norm_key == "class_group_in":
        wanted = list(val) if isinstance(val, list) else [val]
        return class_group in wanted
    if norm_key == "scene_tier_in":
        wanted = list(val) if isinstance(val, list) else [val]
        return scene_tier in wanted

    spec_entry = _V3_CLAUSE_SPEC.get(norm_key)
    if spec_entry is None:
        # Unknown clause — not silently dropped. Log and treat as missing so
        # the caller can surface it; the rule will not fire via this clause.
        missing_fields.append(f"unknown_clause:{key}")
        return None

    field, getter_kind, comparator = spec_entry

    if getter_kind == "num":
        got = _get_numeric_signal(row, field, default=V3_SENTINEL_MISSING)
        if got is V3_SENTINEL_MISSING:
            # REQUIRED per v3 inputs.required_per_row. Don't invent; log and
            # treat as "clause cannot evaluate" so we don't fire a rule that
            # depended on it.
            missing_fields.append(f"required_missing:{field}")
            return None
    elif getter_kind == "num_reserved":
        got = _get_numeric_signal(row, field, default=V3_SENTINEL_MISSING)
        if got is V3_SENTINEL_MISSING:
            missing_fields.append(f"reserved_missing:{field}")
            return None
    elif getter_kind == "str_reserved":
        got = _get_string_signal(row, field, default=V3_SENTINEL_MISSING)
        if got is V3_SENTINEL_MISSING:
            missing_fields.append(f"reserved_missing:{field}")
            return None
    elif getter_kind == "bool_reserved_with_diag_flag_fallback":
        got = _get_bool_signal(row, field, default=V3_SENTINEL_MISSING)
        if got is V3_SENTINEL_MISSING:
            # fall back to inspecting diagnostic_flags string for the token
            diag = _get_string_signal(row, "diagnostic_flags", default=V3_SENTINEL_MISSING)
            if diag is V3_SENTINEL_MISSING:
                missing_fields.append(f"reserved_missing:{field}")
                return None
            got = "cross_modal_conflict" in diag
    else:
        missing_fields.append(f"unsupported_getter:{getter_kind}:{field}")
        return None

    resolved = _resolve_threshold(val, thresholds)

    if comparator == "gte":
        return float(got) >= float(resolved)
    if comparator == "lt":
        return float(got) < float(resolved)
    if comparator == "eq":
        return got == resolved
    missing_fields.append(f"unsupported_comparator:{comparator}:{key}")
    return None


def _eval_clause_list(
    items: Any,
    op: str,
    row: Dict[str, Any],
    class_group: str,
    scene_tier: str,
    thresholds: Dict[str, Any],
    missing_fields: List[str],
) -> Optional[bool]:
    """Evaluate a list of atomic clauses combined with `op` ('all' / 'any').

    Each element of `items` is a one-key dict such as {"score_gte": 0.28}.
    None results (skipped because of reserved-field missing) are combined as:
      - 'any': ignore (treat as False for the skipped branch, rule can still
               fire from another branch)
      - 'all': treat as False (missing required info cannot satisfy the
               conjunction)

    Returns True / False / None. None is returned only when the list
    collapses entirely to Nones under 'any' (no branch could evaluate).
    """
    if not items:
        return True
    resolved_any = False
    all_none = True
    for entry in items:
        if not isinstance(entry, dict) or len(entry) != 1:
            missing_fields.append(f"malformed_clause_entry:{entry!r}")
            continue
        (k, v), = entry.items()
        got = _eval_atomic_clause(k, v, row, class_group, scene_tier, thresholds, missing_fields)
        if got is None:
            if op == "all":
                return False
            continue
        all_none = False
        if op == "any":
            if got:
                return True
        else:  # 'all'
            if not got:
                return False
            resolved_any = True
    if op == "any":
        return False if not all_none else None
    # 'all'
    return True if resolved_any or all(False for _ in ()) else True


def _eval_applies_when(
    applies: Dict[str, Any],
    row: Dict[str, Any],
    class_group: str,
    scene_tier: str,
    thresholds: Dict[str, Any],
    missing_fields: List[str],
) -> bool:
    """Evaluate a v3 rule's applies_when block.

    Semantics:
      * Each top-level key is a conjunction clause, EXCEPT special keys that
        prefix 'and_any', which are disjunctions.
      * Atomic clause keys map through _V3_CLAUSE_SPEC.
      * Keys 'class_group_in' / 'scene_tier_in' are atomic.
      * Keys starting with 'and_any' take a list of one-key dicts (OR over
        the list; rule fires on this branch if any element is true).
      * Special keys used by the v3 spec today that we also support:
          - 'not'       : a dict with a single atomic clause that MUST be false
          - 'prefer_cross_modal_if_available' : atomic clause; skipped if
            reserved field is missing (does not fail the rule)
          - 'or_cross_modal_consistency_gte'  : when combined with a
            'prefer_cross_modal_if_available' block, acts as a second OR branch
    """
    if not applies:
        return False

    # Collect the 'prefer/or' pair separately so we can OR them without
    # them forcing the whole rule to fail when reserved is missing.
    prefer_clause = applies.get("prefer_cross_modal_if_available")
    or_clause_val = applies.get("or_cross_modal_consistency_gte")

    for key, val in applies.items():
        if key in ("prefer_cross_modal_if_available", "or_cross_modal_consistency_gte"):
            continue

        if key == "not":
            if not isinstance(val, dict):
                missing_fields.append(f"malformed_not_block:{val!r}")
                return False
            (nk, nv), = val.items()
            got = _eval_atomic_clause(nk, nv, row, class_group, scene_tier, thresholds, missing_fields)
            if got is None:
                # missing -> cannot confirm the NOT condition; be conservative and
                # allow the rule to continue (treat as 'not False' == 'True')
                # but log.
                missing_fields.append(f"not_clause_unknown:{nk}")
                continue
            if got:
                return False
            continue

        if key.startswith("and_any"):
            if not isinstance(val, list):
                missing_fields.append(f"malformed_and_any:{key}")
                return False
            ok = _eval_clause_list(val, "any", row, class_group, scene_tier, thresholds, missing_fields)
            if ok is None:
                # All branches missing -> cannot satisfy this disjunction
                missing_fields.append(f"and_any_all_missing:{key}")
                return False
            if not ok:
                return False
            continue

        # Atomic clause (conjunction)
        got = _eval_atomic_clause(key, val, row, class_group, scene_tier, thresholds, missing_fields)
        if got is None:
            return False
        if not got:
            return False

    # Handle the prefer/or cross-modal pair after the main conjunction.
    if prefer_clause is not None or or_clause_val is not None:
        branch_results: List[Optional[bool]] = []
        if isinstance(prefer_clause, dict) and len(prefer_clause) == 1:
            (pk, pv), = prefer_clause.items()
            branch_results.append(
                _eval_atomic_clause(pk, pv, row, class_group, scene_tier, thresholds, missing_fields)
            )
        if or_clause_val is not None:
            branch_results.append(
                _eval_atomic_clause("cross_modal_consistency_gte", or_clause_val,
                                    row, class_group, scene_tier, thresholds, missing_fields)
            )
        # If both branches are None (no evidence), honor missing_field_policy:
        # skip this disjunction (neither proves nor disproves the rule).
        # If any branch is True -> OK. If all resolved branches are False -> fail.
        resolved = [b for b in branch_results if b is not None]
        if resolved and not any(resolved):
            return False
        # else: at least one True, or all None (skipped) -> continue

    return True


def _eval_downgrade_or_escalate(
    block: Optional[Dict[str, Any]],
    row: Dict[str, Any],
    class_group: str,
    scene_tier: str,
    thresholds: Dict[str, Any],
    missing_fields: List[str],
) -> Optional[bool]:
    """Return True if the downgrade/escalate block fires, False if not, None
    if the block cannot be evaluated because all clauses were skipped."""
    if not block:
        return False
    op = "all" if "all" in block else ("any" if "any" in block else None)
    if op is None:
        return False
    items = block[op]
    got = _eval_clause_list(items, op, row, class_group, scene_tier, thresholds, missing_fields)
    return got


def assign_proxy_label_v3(row: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    """v3 rule dispatch.

    Returns a dict with keys:
      target_level, target_value, sample_weight, rule_id,
      rules_fired (list, ordered — will usually be just [rule_id] but allows
      downgrade/escalate markers), class_group, scene_tier,
      missing_fields (list).

    The caller decides what to persist to JSONL (if anything).
    """
    thresholds = spec.get("rule_thresholds") or {}
    taxonomy = (spec.get("target_taxonomy") or {}).get("levels") or {}
    rule_order = spec.get("rule_order") or []
    rules = spec.get("rules") or {}

    class_group = _class_group_for_v3(row.get("proposal_class_name"), spec)
    scene_tier = _scene_tier_for_v3(row.get("bag_id"), spec)

    missing_fields: List[str] = []

    for rule_id in rule_order:
        rule = rules.get(rule_id)
        if not rule:
            missing_fields.append(f"rule_order_refs_missing:{rule_id}")
            continue
        applies = rule.get("applies_when") or {}
        if not _eval_applies_when(applies, row, class_group, scene_tier,
                                  thresholds, missing_fields):
            continue

        target_level = rule.get("target_level", "ambiguous")
        rules_fired: List[str] = [rule_id]

        # downgrade_to / downgrade_when
        if "downgrade_to" in rule and "downgrade_when" in rule:
            dg_hit = _eval_downgrade_or_escalate(
                rule.get("downgrade_when"), row, class_group, scene_tier,
                thresholds, missing_fields,
            )
            if dg_hit is True:
                target_level = rule["downgrade_to"]
                rules_fired.append(f"{rule_id}:downgrade_to_{target_level}")

        # escalate_to / escalate_when (e.g. R10)
        if "escalate_to" in rule and "escalate_when" in rule:
            es_hit = _eval_downgrade_or_escalate(
                rule.get("escalate_when"), row, class_group, scene_tier,
                thresholds, missing_fields,
            )
            if es_hit is True:
                target_level = rule["escalate_to"]
                rules_fired.append(f"{rule_id}:escalate_to_{target_level}")

        level_entry = taxonomy.get(target_level) or {}
        target_value = float(level_entry.get("value", 0.4))
        sample_weight = float(level_entry.get("sample_weight", 0.45))

        return {
            "target_level": target_level,
            "target_value": target_value,
            "sample_weight": sample_weight,
            "rule_id": rule_id,
            "rules_fired": rules_fired,
            "class_group": class_group,
            "scene_tier": scene_tier,
            "missing_fields": sorted(set(missing_fields)),
        }

    # Safety fallback — should never fire because R12_default_ambiguous exists.
    level_entry = taxonomy.get("ambiguous") or {}
    return {
        "target_level": "ambiguous",
        "target_value": float(level_entry.get("value", 0.4)),
        "sample_weight": float(level_entry.get("sample_weight", 0.45)),
        "rule_id": "UNMATCHED_FALLBACK",
        "rules_fired": ["UNMATCHED_FALLBACK"],
        "class_group": class_group,
        "scene_tier": scene_tier,
        "missing_fields": sorted(set(missing_fields + ["no_rule_matched"])),
    }


def _v3_enrich_row_from_aligned(row: Dict[str, Any], root: str) -> Dict[str, Any]:
    """Enrich a paired-manifest row with the v3-required fields that live in
    the aligned record JSON (reachable via `aligned_record_path`).

    Mapping (non-invasive; only reads disk, never writes):
        class_name                              -> proposal_class_name
        aligned.feature_dict.box_area_frac_of_frame
                                                -> box_area_frac_of_frame
        context.summary.water_area_frac         -> frame_water_area_frac

    If `aligned_record_path` is absent or unreadable, the row is returned
    unchanged; the caller's required-field check will then surface the gap.
    """
    out = dict(row)
    if "proposal_class_name" not in out and "class_name" in out:
        out["proposal_class_name"] = out["class_name"]

    arp = row.get("aligned_record_path")
    if not arp:
        return out
    if not os.path.isabs(arp):
        arp_abs = os.path.join(root, arp)
    else:
        arp_abs = arp
    if not os.path.isfile(arp_abs):
        return out
    try:
        with open(arp_abs, "r", encoding="utf-8") as fh:
            aligned_rec = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return out

    aligned = aligned_rec.get("aligned") or {}
    feat = aligned.get("feature_dict") or {}
    if "box_area_frac_of_frame" not in out and "box_area_frac_of_frame" in feat:
        out["box_area_frac_of_frame"] = feat["box_area_frac_of_frame"]

    ctx = aligned_rec.get("context") or {}
    summary = ctx.get("summary") or {}
    if "frame_water_area_frac" not in out and "water_area_frac" in summary:
        out["frame_water_area_frac"] = summary["water_area_frac"]

    return out


def _v3_check_required_fields(row: Dict[str, Any], spec: Dict[str, Any]) -> List[str]:
    """Return the list of v3 required fields absent from this row."""
    req = ((spec.get("inputs") or {}).get("required_per_row")) or []
    missing: List[str] = []
    for f in req:
        if f not in row:
            missing.append(f)
            continue
        val = row[f]
        if val is None:
            missing.append(f)
            continue
        # numeric fields: reject NaN
        if f in ("score", "iou_water_mask_box", "water_frac_inside_box",
                 "frame_water_area_frac", "box_area_frac_of_frame"):
            try:
                fv = float(val)
            except (TypeError, ValueError):
                missing.append(f)
                continue
            if math.isnan(fv):
                missing.append(f)
    return missing


# =============================================================================
# CLI
# =============================================================================

def _is_v3_spec(spec: Dict[str, Any]) -> bool:
    ver = str(spec.get("reliability_label_spec_version", "1.0"))
    return ver.startswith("3.")


def _run_v1_v2_pipeline(
    spec: Dict[str, Any],
    spec_sha256: str,
    spec_path: str,
    manifest_path: str,
    out_jsonl: Optional[str],
    dry_run: bool,
    limit: Optional[int],
    root: str,
) -> int:
    label_schema = spec.get("reliability_label_spec_version", "unknown")

    rows_out: List[Dict[str, Any]] = []
    hist_rules: Counter = Counter()
    hist_y: Counter = Counter()
    hist_tier: Counter = Counter()

    with open(manifest_path, "r", encoding="utf-8") as mf:
        for i, line in enumerate(mf):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            y, w, fired, tier = assign_proxy_label(row, spec)
            hist_y[y] += 1
            hist_tier[tier] += 1
            for r in fired:
                hist_rules[r] += 1

            schema_tag = "reliability_proxy_label_v2" if str(label_schema).startswith("2.") else "reliability_proxy_label_v1"
            rec = {
                "schema_version": schema_tag,
                "reliability_label_spec_version": label_schema,
                "generator": spec.get("generator_name", "reliability_proxy_rules"),
                "label_spec_path": os.path.relpath(spec_path, root) if spec_path.startswith(root) else spec_path,
                "label_spec_sha256": spec_sha256,
                "frame_id": row["frame_id"],
                "proposal_index": int(row["proposal_index"]),
                "bag_id": row["bag_id"],
                "y_reliable": y,
                "sample_weight": w,
                "provenance": {
                    "bag_tier": tier,
                    "rules_fired": fired,
                    "signals": {
                        "score": float(row["score"]),
                        "iou_water_mask_box": float(row["iou_water_mask_box"]),
                        "water_frac_inside_box": float(row["water_frac_inside_box"]),
                    },
                },
            }
            rows_out.append(rec)

    report = {
        "schema_version": "reliability_label_run_report_v1",
        "reliability_label_spec_version": label_schema,
        "label_spec_sha256": spec_sha256,
        "n_labels": len(rows_out),
        "manifest_path": os.path.relpath(manifest_path, root) if manifest_path.startswith(root) else manifest_path,
        "y_hist": {str(k): v for k, v in hist_y.items()},
        "bag_tier_hist": dict(hist_tier),
        "rules_fired_hist": dict(hist_rules),
        "generator_script": "training/labels/generate_reliability_labels.py",
        "dry_run": bool(dry_run),
    }

    if dry_run or out_jsonl is None:
        print("[generate_reliability_labels] DRY RUN (v1/v2): no JSONL written.")
        print(json.dumps(report, indent=2))
        return 0

    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
    report_path = out_jsonl.replace(".jsonl", "_report.json")
    with open(out_jsonl, "w", encoding="utf-8") as out:
        for rec in rows_out:
            out.write(json.dumps(rec) + "\n")
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2)
    print(f"Wrote {len(rows_out)} labels -> {out_jsonl}")
    print(f"Wrote report -> {report_path}")
    return 0


def _run_v3_pipeline(
    spec: Dict[str, Any],
    spec_sha256: str,
    spec_path: str,
    manifest_path: str,
    out_jsonl: Optional[str],
    dry_run: bool,
    limit: Optional[int],
    root: str,
) -> int:
    """v3 pipeline.

    Writes labels ONLY if --out_jsonl is supplied AND --dry-run is NOT set.
    Enforces output-filename policy (v3 output must not overwrite v2).
    """
    label_schema = spec.get("reliability_label_spec_version", "unknown")

    rows_out: List[Dict[str, Any]] = []
    hist_rules: Counter = Counter()
    hist_level: Counter = Counter()
    hist_group: Counter = Counter()
    hist_tier: Counter = Counter()
    missing_required_rows = 0
    missing_field_tokens: Counter = Counter()

    with open(manifest_path, "r", encoding="utf-8") as mf:
        for i, line in enumerate(mf):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row = _v3_enrich_row_from_aligned(row, root)

            missing_required = _v3_check_required_fields(row, spec)
            if missing_required:
                missing_required_rows += 1
                if not dry_run:
                    raise RuntimeError(
                        f"v3 required field(s) missing on manifest row {i}: "
                        f"{missing_required}. Refusing to invent values. "
                        "Fix the manifest, or run with --dry-run to preview."
                    )
                continue

            res = assign_proxy_label_v3(row, spec)
            hist_level[res["target_level"]] += 1
            hist_group[res["class_group"]] += 1
            hist_tier[res["scene_tier"]] += 1
            for r in res["rules_fired"]:
                hist_rules[r] += 1
            for mf_tok in res["missing_fields"]:
                missing_field_tokens[mf_tok] += 1

            rec = {
                "schema_version": "reliability_proxy_label_v3",
                "reliability_label_spec_version": label_schema,
                "generator": spec.get("generator_name", "reliability_proxy_rules_v3"),
                "label_spec_path": os.path.relpath(spec_path, root) if spec_path.startswith(root) else spec_path,
                "label_spec_sha256": spec_sha256,
                "frame_id": row.get("frame_id"),
                "proposal_index": int(row["proposal_index"]) if "proposal_index" in row else None,
                "bag_id": row.get("bag_id"),
                "proposal_class_name": row.get("proposal_class_name"),
                "target_level": res["target_level"],
                "target_value": res["target_value"],
                "sample_weight": res["sample_weight"],
                "provenance": {
                    "rule_id": res["rule_id"],
                    "rules_fired": res["rules_fired"],
                    "class_group": res["class_group"],
                    "scene_tier": res["scene_tier"],
                    "target_level": res["target_level"],
                    "missing_fields_used_or_skipped": res["missing_fields"],
                    "signals": {
                        "score": _get_numeric_signal(row, "score", default=None),
                        "iou_water_mask_box": _get_numeric_signal(row, "iou_water_mask_box", default=None),
                        "water_frac_inside_box": _get_numeric_signal(row, "water_frac_inside_box", default=None),
                        "frame_water_area_frac": _get_numeric_signal(row, "frame_water_area_frac", default=None),
                        "box_area_frac_of_frame": _get_numeric_signal(row, "box_area_frac_of_frame", default=None),
                    },
                },
            }
            rows_out.append(rec)

    report = {
        "schema_version": "reliability_label_run_report_v3",
        "reliability_label_spec_version": label_schema,
        "label_spec_sha256": spec_sha256,
        "n_rows_processed": len(rows_out),
        "n_rows_missing_required_fields": missing_required_rows,
        "manifest_path": os.path.relpath(manifest_path, root) if manifest_path.startswith(root) else manifest_path,
        "target_level_hist": dict(hist_level),
        "rules_fired_hist": dict(hist_rules),
        "class_group_hist": dict(hist_group),
        "scene_tier_hist": dict(hist_tier),
        "missing_field_tokens": dict(missing_field_tokens),
        "generator_script": "training/labels/generate_reliability_labels.py",
        "dry_run": bool(dry_run),
    }

    if dry_run:
        print("[generate_reliability_labels] DRY RUN (v3): no JSONL written.")
        print(json.dumps(report, indent=2))
        return 0

    if out_jsonl is None:
        print("[generate_reliability_labels] v3 preview complete (no --out_jsonl given). No JSONL written.")
        print(json.dumps(report, indent=2))
        return 0

    # Output-filename safety
    out_rel = os.path.relpath(out_jsonl, root) if out_jsonl.startswith(root) else out_jsonl
    banned = [
        "data/labels/reliability_proxy_v2_dino_mask2former.jsonl",
    ]
    for b in banned:
        if out_rel == b or out_jsonl.endswith(b):
            raise RuntimeError(
                f"Refusing to write v3 labels to v2 artifact path {b}. "
                "Per configs/label_spec_reliability_v3.yaml immutability "
                "block, v3 must use a NEW filename (pattern "
                "data/labels/reliability_proxy_v3_*.jsonl)."
            )
    base = os.path.basename(out_jsonl)
    if not base.startswith("reliability_proxy_v3_"):
        raise RuntimeError(
            f"Refusing to write v3 labels to {out_jsonl}: filename must "
            "start with 'reliability_proxy_v3_' per spec immutability block."
        )

    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
    report_path = out_jsonl.replace(".jsonl", "_report.json")
    with open(out_jsonl, "w", encoding="utf-8") as out:
        for rec in rows_out:
            out.write(json.dumps(rec) + "\n")
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2)
    print(f"Wrote {len(rows_out)} v3 labels -> {out_jsonl}")
    print(f"Wrote report -> {report_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate proxy reliability labels (Phase 5).")
    ap.add_argument("--config", default=os.path.join(_ROOT, "configs", "phase5_reliability_train.yaml"))
    ap.add_argument(
        "--out_jsonl",
        default=None,
        help="Override output labels jsonl (default: label_artifact from config). "
             "v3 output must use a NEW filename (reliability_proxy_v3_*.jsonl).",
    )
    ap.add_argument(
        "--spec",
        default=None,
        help="Override label_spec_path from --config. Useful for v3 dry-run.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview-only: run label assignment in memory and print a report; "
             "never write the JSONL. For v3 this is the recommended first-run mode.",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N manifest rows (useful with --dry-run).",
    )
    ap.add_argument(
        "--manifest",
        default=None,
        help="Override input paired manifest path (default: cfg.proposal_paired_manifest). "
             "Intended for v3 dry-runs against the v3-enriched manifest in "
             "data/paired/dino_mask2former/v3_label_inputs/. Does not change the v2 default.",
    )
    args = ap.parse_args()

    cfg_path = args.config
    cfg = load_yaml_path(cfg_path if os.path.isabs(cfg_path) else os.path.join(_ROOT, cfg_path))
    cfg.setdefault("project_root", _ROOT)
    cfg = merge_paired_stack_paths(cfg)

    root = cfg["project_root"]
    spec_rel = args.spec or cfg.get("label_spec_path", "configs/label_spec_reliability_v1.yaml")
    spec_path = resolve_under(root, spec_rel)
    with open(spec_path, "r", encoding="utf-8") as f:
        spec_raw = f.read()
    spec = yaml.safe_load(spec_raw)
    spec_sha256 = hashlib.sha256(spec_raw.encode("utf-8")).hexdigest()

    manifest_rel = args.manifest or cfg["proposal_paired_manifest"]
    manifest_path = resolve_under(root, manifest_rel)
    out_jsonl = args.out_jsonl
    if out_jsonl is None and not args.dry_run and not _is_v3_spec(spec):
        out_jsonl = resolve_under(root, cfg.get("label_artifact", "data/labels/reliability_proxy_v1.jsonl"))

    if _is_v3_spec(spec):
        return _run_v3_pipeline(spec, spec_sha256, spec_path, manifest_path,
                                out_jsonl, args.dry_run, args.limit, root)
    return _run_v1_v2_pipeline(spec, spec_sha256, spec_path, manifest_path,
                               out_jsonl, args.dry_run, args.limit, root)


if __name__ == "__main__":
    raise SystemExit(main())

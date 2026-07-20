#!/usr/bin/env python3
"""
Summarize human labels from a v3 failure-review packet.

Reads <packet>/sheets/v3_failure_review_label_sheet.csv and produces, under
<packet>/analysis/:

  summary_by_stratum.csv
  summary_by_class.csv
  summary_by_bag.csv
  issue_tag_histogram.csv
  likely_false_positive_clutter.csv
  likely_false_negative_watercraft.csv
  class_wrong_and_misleading.csv
  fix_hypothesis_votes.csv
  analysis_summary.json

This script READS only. It never writes to active configs / runtime state /
model files, and never runs training / eval. --smoke validates the CSV + packet
without producing analysis outputs.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

TAU_CHAR = 0.825


def _read_sheet(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    if not path.exists():
        return rows
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def _labeled_rows(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    return [r for r in rows if (r.get("reviewer_trust_label") or "").strip()]


def _write_csv(path: Path, rows: List[Dict[str, Any]], fields: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _count_by(rows: List[Dict[str, str]], key: str) -> List[Dict[str, Any]]:
    c: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in rows:
        k = r.get(key) or ""
        c[k][r.get("reviewer_trust_label") or ""] += 1
    out = []
    for k in sorted(c):
        total = sum(c[k].values())
        row = {key: k, "total": total}
        for lbl in ("useful_clear", "useful_degraded", "ambiguous", "not_useful"):
            row[f"n_{lbl}"] = c[k].get(lbl, 0)
        out.append(row)
    return out


def run_smoke(packet: Path) -> int:
    sheet = packet / "sheets" / "v3_failure_review_label_sheet.csv"
    cand = packet / "selected_events" / "review_candidates.json"
    ok = sheet.exists() and cand.exists()
    n = len(_read_sheet(sheet))
    labeled = len(_labeled_rows(_read_sheet(sheet)))
    print(json.dumps({
        "packet": str(packet),
        "sheet_exists": sheet.exists(),
        "candidate_json_exists": cand.exists(),
        "n_rows": n,
        "n_labeled": labeled,
    }, indent=2))
    return 0 if ok else 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    packet = Path(args.packet).resolve()
    if args.smoke:
        sys.exit(run_smoke(packet))

    sheet_path = packet / "sheets" / "v3_failure_review_label_sheet.csv"
    rows = _read_sheet(sheet_path)
    if not rows:
        print(f"[analyze] no rows in {sheet_path}", file=sys.stderr)
        sys.exit(2)
    lab = _labeled_rows(rows)
    if not lab:
        print("[analyze] no labels filled in yet. Nothing to summarize.", file=sys.stderr)
        sys.exit(0)

    out_dir = packet / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    # by stratum
    _write_csv(out_dir / "summary_by_stratum.csv",
               _count_by(lab, "stratum"),
               ["stratum", "total", "n_useful_clear", "n_useful_degraded", "n_ambiguous", "n_not_useful"])
    _write_csv(out_dir / "summary_by_class.csv",
               _count_by(lab, "proposal_class_name"),
               ["proposal_class_name", "total", "n_useful_clear", "n_useful_degraded", "n_ambiguous", "n_not_useful"])
    _write_csv(out_dir / "summary_by_bag.csv",
               _count_by(lab, "bag_id"),
               ["bag_id", "total", "n_useful_clear", "n_useful_degraded", "n_ambiguous", "n_not_useful"])

    # issue tag histogram
    tag_counter: collections.Counter = collections.Counter()
    for r in lab:
        for t in (r.get("issue_tags") or "").split(";"):
            t = t.strip()
            if t:
                tag_counter[t] += 1
    tag_rows = [{"issue_tag": t, "count": n} for t, n in tag_counter.most_common()]
    _write_csv(out_dir / "issue_tag_histogram.csv", tag_rows, ["issue_tag", "count"])

    # likely false positive clutter: v3 accepted but reviewer says not_useful or ambiguous
    fp_rows = [r for r in lab
               if (float(r.get("prob_reliable") or 0.0) >= TAU_CHAR)
               and r.get("reviewer_trust_label") in {"not_useful", "ambiguous"}]
    _write_csv(out_dir / "likely_false_positive_clutter.csv", fp_rows,
               ["review_id", "bag_id", "proposal_class_name", "prob_reliable",
                "reviewer_trust_label", "class_label_assessment", "issue_tags",
                "reviewer_notes"])

    # likely false negative watercraft: v3 rejected but reviewer says useful_*
    fn_rows = [r for r in lab
               if (float(r.get("prob_reliable") or 0.0) < TAU_CHAR)
               and r.get("reviewer_trust_label") in {"useful_clear", "useful_degraded"}]
    _write_csv(out_dir / "likely_false_negative_watercraft.csv", fn_rows,
               ["review_id", "bag_id", "proposal_class_name", "prob_reliable",
                "reviewer_trust_label", "class_label_assessment", "issue_tags",
                "reviewer_notes"])

    # class_wrong_and_misleading
    cwm = [r for r in lab if r.get("class_label_assessment") == "class_wrong_and_misleading"]
    cwm_by_class: collections.Counter = collections.Counter(r.get("proposal_class_name") or "" for r in cwm)
    _write_csv(out_dir / "class_wrong_and_misleading.csv",
               [{"proposal_class_name": k, "count": v} for k, v in cwm_by_class.most_common()],
               ["proposal_class_name", "count"])

    # fix-hypothesis votes
    hypotheses = ["likely_label_rule_problem", "likely_feature_problem", "likely_training_problem"]
    fix_rows = [{"hypothesis": h, "count": tag_counter.get(h, 0)} for h in hypotheses]
    _write_csv(out_dir / "fix_hypothesis_votes.csv", fix_rows, ["hypothesis", "count"])

    summary = {
        "schema_version": "v3_failure_review_analysis_v1",
        "packet": str(packet),
        "n_rows_total": len(rows),
        "n_labeled": len(lab),
        "n_likely_false_positive_clutter": len(fp_rows),
        "n_likely_false_negative_watercraft": len(fn_rows),
        "n_class_wrong_and_misleading": len(cwm),
        "top_issue_tags": tag_counter.most_common(15),
        "fix_hypothesis_votes": {h: tag_counter.get(h, 0) for h in hypotheses},
    }
    with open(out_dir / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

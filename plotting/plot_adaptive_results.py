#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def q(x, p):
    return float(np.quantile(x, p))


def summarize(df, name):
    out = {}
    for col in ["trust_final", "trust_curve", "trust_ml", "trust_conf", "perf_pred"]:
        if col not in df.columns:
            continue
        s = df[col].to_numpy(dtype=float)
        s = s[np.isfinite(s)]
        out[col] = {
            "n": int(s.size),
            "mean": float(s.mean()) if s.size else float("nan"),
            "p05": q(s, 0.05) if s.size else float("nan"),
            "p10": q(s, 0.10) if s.size else float("nan"),
            "p50": q(s, 0.50) if s.size else float("nan"),
            "p90": q(s, 0.90) if s.size else float("nan"),
            "p95": q(s, 0.95) if s.size else float("nan"),
        }
    out["_name"] = name
    return out


def alarm_rate(df, thr):
    s = df["trust_final"].to_numpy(dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan")
    return float(np.mean(s < thr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--alarm_quantile", type=float, default=0.05, help="pick alarm_trust from base quantile")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(args.base_csv)
    test = pd.read_csv(args.test_csv)

    # Sanity sort
    if "ros_time" in base.columns:
        base = base.sort_values(["run_id", "ros_time"]).reset_index(drop=True)
    if "ros_time" in test.columns:
        test = test.sort_values(["run_id", "ros_time"]).reset_index(drop=True)

    # Choose alarm threshold from base quantile
    base_tf = base["trust_final"].to_numpy(dtype=float)
    base_tf = base_tf[np.isfinite(base_tf)]
    alarm_thr = float(np.quantile(base_tf, args.alarm_quantile))

    # Save summary table
    summ = []
    for df, name in [(base, "base"), (test, "test")]:
        s = summarize(df, name)
        for k, v in s.items():
            if k == "_name":
                continue
            row = {"dataset": name, "metric": k, **v}
            summ.append(row)
    summ_df = pd.DataFrame(summ)
    summ_path = out_dir / "adaptive_summary.csv"
    summ_df.to_csv(summ_path, index=False)

    # Save threshold + alarm rates
    rates = {
        "alarm_quantile": args.alarm_quantile,
        "alarm_trust": alarm_thr,
        "alarm_rate_base": alarm_rate(base, alarm_thr),
        "alarm_rate_test": alarm_rate(test, alarm_thr),
    }
    rates_df = pd.DataFrame([rates])
    rates_path = out_dir / "adaptive_thresholds.csv"
    rates_df.to_csv(rates_path, index=False)

    # Plot 1: trust_final over time (two panels)
    fig = plt.figure()
    plt.plot(base["ros_time"], base["trust_final"])
    plt.axhline(alarm_thr)
    plt.title("Base: trust_final vs time")
    plt.xlabel("ros_time (sec)")
    plt.ylabel("trust_final")
    fig.savefig(out_dir / "trust_final_base.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig = plt.figure()
    plt.plot(test["ros_time"], test["trust_final"])
    plt.axhline(alarm_thr)
    plt.title("Test: trust_final vs time")
    plt.xlabel("ros_time (sec)")
    plt.ylabel("trust_final")
    fig.savefig(out_dir / "trust_final_test.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: distributions (trust_final)
    fig = plt.figure()
    b = base["trust_final"].to_numpy(dtype=float)
    t = test["trust_final"].to_numpy(dtype=float)
    b = b[np.isfinite(b)]
    t = t[np.isfinite(t)]
    plt.boxplot([b, t], labels=["base", "test"])
    plt.axhline(alarm_thr)
    plt.title("trust_final distribution")
    plt.ylabel("trust_final")
    fig.savefig(out_dir / "trust_final_boxplot.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: components comparison (means)
    comps = ["trust_curve", "trust_ml", "trust_conf"]
    fig = plt.figure()
    xb = []
    xt = []
    labels = []
    for c in comps:
        if c in base.columns and c in test.columns:
            xb.append(np.nanmean(base[c].to_numpy(dtype=float)))
            xt.append(np.nanmean(test[c].to_numpy(dtype=float)))
            labels.append(c)
    x = np.arange(len(labels))
    plt.bar(x - 0.2, xb, width=0.4)
    plt.bar(x + 0.2, xt, width=0.4)
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.title("Mean trust components (base vs test)")
    plt.ylabel("mean value")
    fig.savefig(out_dir / "trust_components_means.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Wrote:")
    print(" ", summ_path)
    print(" ", rates_path)
    print(" ", out_dir / "trust_final_base.png")
    print(" ", out_dir / "trust_final_test.png")
    print(" ", out_dir / "trust_final_boxplot.png")
    print(" ", out_dir / "trust_components_means.png")
    print("\nRecommended alarm_trust (base quantile):", alarm_thr)
    print("Alarm rate base:", rates["alarm_rate_base"])
    print("Alarm rate test:", rates["alarm_rate_test"])


if __name__ == "__main__":
    main()


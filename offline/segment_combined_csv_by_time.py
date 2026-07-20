#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
CAMERA_ROOT = os.path.normpath(os.path.join(_HERE, os.pardir))
BASE = os.path.join(CAMERA_ROOT, "outputs")
CSV_IN = os.path.join(BASE, "csv", "live_newbags.csv")
OUT_TXT = os.path.join(BASE, "reports", "combined_csv_segments.txt")

if not os.path.exists(CSV_IN):
    raise SystemExit(f"Missing: {CSV_IN}")

df = pd.read_csv(CSV_IN)
if "ros_time" not in df.columns:
    raise SystemExit("live_newbags.csv does not have ros_time column. Cannot segment by time jumps.")

t = pd.to_numeric(df["ros_time"], errors="coerce").to_numpy()
idx = np.arange(len(t))
good = np.isfinite(t)
t = t[good]
idx = idx[good]

# Differences between consecutive rows (in ros_time seconds)
dt = np.diff(t)

# Heuristics for bag boundary:
# - negative jump (time reset)
# - huge positive jump (gap) -> likely bag transition or missing playback
NEG_JUMP = -0.01
HUGE_GAP = 10.0  # seconds; adjust if your bags have large pauses
cuts = np.where((dt < NEG_JUMP) | (dt > HUGE_GAP))[0]  # cut after this index in filtered space

# Convert to segment boundaries in filtered index space
boundaries = [0] + (cuts + 1).tolist() + [len(t)]

lines = []
lines.append("Combined CSV segmentation by ros_time discontinuities")
lines.append(f"Input: {CSV_IN}")
lines.append(f"Rows total: {len(df)}  Rows with valid ros_time: {len(t)}")
lines.append(f"Rule: dt < {NEG_JUMP} OR dt > {HUGE_GAP} triggers a boundary")
lines.append("")

for s, e in zip(boundaries[:-1], boundaries[1:]):
    seg_rows = (idx[s], idx[e-1])
    seg_len = int(e - s)
    t0 = float(t[s])
    t1 = float(t[e-1])
    dur = float(t1 - t0)
    # Basic health stats for this segment if present
    trust_p05 = ""
    if "trust_final" in df.columns:
        seg_tf = pd.to_numeric(df.loc[seg_rows[0]:seg_rows[1], "trust_final"], errors="coerce").dropna().to_numpy()
        if seg_tf.size:
            trust_p05 = f" trust_p05={np.quantile(seg_tf,0.05):.4f}"
    lines.append(f"SEG rows[{seg_rows[0]}..{seg_rows[1]}] n={seg_len}  ros_time[{t0:.3f}..{t1:.3f}] dur≈{dur:.2f}s{trust_p05}")

# Also list the exact dt spikes that caused boundaries
lines.append("\nBoundaries (dt spikes):")
for c in cuts:
    lines.append(f" cut_at_filtered_index={c}  dt={dt[c]:.3f}  row_before={idx[c]} row_after={idx[c+1]}  t_before={t[c]:.3f} t_after={t[c+1]:.3f}")

os.makedirs(os.path.dirname(OUT_TXT), exist_ok=True)
with open(OUT_TXT, "w") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
print("\nWrote:", OUT_TXT)

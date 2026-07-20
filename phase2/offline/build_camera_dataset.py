#!/usr/bin/env python3
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
CAMERA_ROOT_DEFAULT = os.path.normpath(os.path.join(_HERE, os.pardir))
PHENOMENA = ["rain", "fog", "drop", "sunny"]


def parse_level_from_filename(path):
    """
    Expects filenames like '20.xlsx', '40.xlsx', '100.xlsx'.
    Returns int level or None if not matched.
    """
    m = re.match(r"^(\d+)\.xlsx$", path.name.lower())
    if not m:
        return None
    return int(m.group(1))


def read_xlsx(path):
    df = pd.read_excel(path, engine="openpyxl")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def add_metadata(df, phenomenon, level, run_id, source_path):
    out = df.copy()
    out.insert(0, "phenomenon", phenomenon)
    out.insert(1, "level", int(level))
    out.insert(2, "run_id", run_id)
    out.insert(3, "source_path", source_path)
    return out


def enforce_columns_union(dfs):
    """
    Makes sure all dfs have the same columns by taking union and adding missing cols as NaN.
    Keeps metadata columns first if present.
    """
    all_cols = []
    seen = set()
    for df in dfs:
        for c in df.columns:
            if c not in seen:
                all_cols.append(c)
                seen.add(c)

    meta = ["phenomenon", "level", "run_id", "source_path"]
    remaining = [c for c in all_cols if c not in meta]
    final_cols = [c for c in meta if c in all_cols] + remaining

    out = []
    for df in dfs:
        for c in final_cols:
            if c not in df.columns:
                df[c] = np.nan
        out.append(df[final_cols])
    return out


def main():
    camera_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(CAMERA_ROOT_DEFAULT)
    out_dir = camera_root / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_path = camera_root / "base.xlsx"
    if not baseline_path.exists():
        raise FileNotFoundError("Missing baseline file: {}".format(baseline_path))

    baseline_df = read_xlsx(baseline_path)
    baseline_df = add_metadata(
        baseline_df,
        phenomenon="base",
        level=0,
        run_id="base_0",
        source_path=str(baseline_path),
    )

    all_dfs = [baseline_df]
    loaded_files = []

    for phen in PHENOMENA:
        phen_dir = camera_root / phen
        if not phen_dir.exists():
            print("[WARN] Missing folder: {} (skipping)".format(phen_dir))
            continue

        for xlsx in sorted(phen_dir.glob("*.xlsx")):
            if xlsx.name.lower() == "base.xlsx":
                continue

            lvl = parse_level_from_filename(xlsx)
            if lvl is None:
                print("[WARN] Skipping non-level xlsx: {}".format(xlsx))
                continue

            df = read_xlsx(xlsx)
            run_id = "{}_{}".format(phen, lvl)
            df = add_metadata(df, phenomenon=phen, level=lvl, run_id=run_id, source_path=str(xlsx))
            all_dfs.append(df)
            loaded_files.append((phen, lvl, str(xlsx), len(df)))

    all_dfs = enforce_columns_union(all_dfs)
    combined = pd.concat(all_dfs, ignore_index=True)

    meta_cols = set(["phenomenon", "level", "run_id", "source_path"])
    for c in combined.columns:
        if c in meta_cols:
            continue
        combined[c] = pd.to_numeric(combined[c], errors="coerce")

    csv_path = out_dir / "camera_all_runs.csv"
    combined.to_csv(csv_path, index=False)

    parquet_path = out_dir / "camera_all_runs.parquet"
    parquet_ok = False
    try:
        combined.to_parquet(parquet_path, index=False)
        parquet_ok = True
    except Exception:
        parquet_ok = False

    report_path = out_dir / "camera_dataset_report.txt"
    with open(report_path, "w") as f:
        f.write("Camera dataset build report\n")
        f.write("Root: {}\n\n".format(camera_root))

        f.write("Loaded files:\n")
        f.write("phenomenon, level, rows, path\n")
        f.write("base, 0, {}, {}\n".format(len(baseline_df), baseline_path))
        for phen, lvl, p, nrows in loaded_files:
            f.write("{}, {}, {}, {}\n".format(phen, lvl, nrows, p))

        f.write("\nCounts by phenomenon and level:\n")
        counts = combined.groupby(["phenomenon", "level"]).size().reset_index(name="rows")
        f.write(counts.to_string(index=False))
        f.write("\n\n")

        f.write("Columns:\n")
        f.write(", ".join(list(combined.columns)))
        f.write("\n\n")

        f.write("Missing value fraction per column (top 20):\n")
        na_frac = (combined.isna().mean()).sort_values(ascending=False).head(20)
        f.write(na_frac.to_string())
        f.write("\n\n")

        f.write("Wrote CSV: {}\n".format(csv_path))
        if parquet_ok:
            f.write("Wrote Parquet: {}\n".format(parquet_path))
        else:
            f.write("Parquet not written (install pyarrow or fastparquet if needed). CSV is available.\n")

    print("[OK] Wrote: {}".format(csv_path))
    if parquet_ok:
        print("[OK] Wrote: {}".format(parquet_path))
    else:
        print("[WARN] Could not write parquet. Install pyarrow or fastparquet if you want parquet output.")
    print("[OK] Wrote: {}".format(report_path))


if __name__ == "__main__":
    main()

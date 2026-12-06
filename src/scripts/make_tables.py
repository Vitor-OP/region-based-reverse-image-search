#!/usr/bin/env python3
"""Aggregate run outputs (results/runs/*) into the deliverable tables in
results/tables/. Every table in the report is regenerated from here.

Reads:
  results/runs/<run>/metrics.csv           (run_baseline / ann ablation runs)
  results/runs/<run>/incremental_cost.csv  (run_incremental)
  results/runs/<run>/incremental_eval.csv
  results/runs/<run>/rebuild_vs_incremental.csv
  results/runs/mast3r/mast3r_local.csv     (MAST3R micro-benchmark)

Writes results/tables/*.csv
"""
import argparse
import glob
import os

import pandas as pd


def collect_metric_runs(results_root):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_root, "runs", "*", "metrics.csv"))):
        run = os.path.basename(os.path.dirname(path))
        # exploratory runs (tuning halves, early slices) stay in results/runs
        # for audit but are excluded from the report tables
        if run.startswith(("tune_", "slice_")):
            continue
        df = pd.read_csv(path)
        df.insert(0, "run", run)
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--results-root", default="results")
    args = ap.parse_args()
    tables = os.path.join(args.results_root, "tables")
    os.makedirs(tables, exist_ok=True)

    all_runs = collect_metric_runs(args.results_root)

    # T1: main benchmark table (retrieval quality)
    cols = ["run", "dataset", "index", "nbits", "probe", "aggregation", "beta",
            "whole_image", "db_size", "n_regions", "latency_ms",
            "protocol", "mAP", "mp1", "mp5", "mp10",
            "recall5", "recall10", "recall100"]
    t1 = all_runs[[c for c in cols if c in all_runs.columns]]
    t1.to_csv(os.path.join(tables, "T1_benchmark_metrics.csv"), index=False)

    # T2: comparison table - baseline vs improvement (medium protocol)
    if len(all_runs):
        med = all_runs[all_runs["protocol"] == "medium"]
        keep = ["run", "dataset", "index", "aggregation", "beta", "mAP",
                "mp5", "recall10", "latency_ms"]
        med[[c for c in keep if c in med.columns]].to_csv(
            os.path.join(tables, "T2_medium_protocol_comparison.csv"), index=False)

    # T3: incremental simulation outputs copied as-is
    for run_dir in sorted(glob.glob(os.path.join(args.results_root, "runs", "*"))):
        for fname, tname in [("incremental_cost.csv", "T3_incremental_cost"),
                              ("incremental_eval.csv", "T3_incremental_eval"),
                              ("rebuild_vs_incremental.csv", "T4_rebuild_vs_incremental")]:
            src = os.path.join(run_dir, fname)
            if os.path.exists(src):
                run = os.path.basename(run_dir)
                df = pd.read_csv(src)
                df.insert(0, "run", run)
                out = os.path.join(tables, tname + ".csv")
                if os.path.exists(out):
                    out_df = pd.read_csv(out)
                    out_df = out_df[out_df["run"] != run]
                    df = pd.concat([out_df, df], ignore_index=True)
                df.to_csv(out, index=False)

    # T5: MAST3R micro-benchmark, if present
    m3 = os.path.join(args.results_root, "mast3r", "mast3r_local.csv")
    if os.path.exists(m3):
        os.makedirs(os.path.join(args.results_root, "tables"), exist_ok=True)
        pd.read_csv(m3).to_csv(os.path.join(tables, "T5_mast3r_local.csv"),
                               index=False)

    print("tables written to", tables)
    print(t1.to_string(max_rows=50) if len(t1) else "no metric runs found")


if __name__ == "__main__":
    main()

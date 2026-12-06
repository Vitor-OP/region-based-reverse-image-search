#!/usr/bin/env python3
"""F6: CSLS lambda tuning on the tuning split (queries 0-34 of each dataset).

Documents the tuning protocol (DECISIONS.md D7): lambda selected on tuning
halves of both datasets; the reported runs use lambda=0.5 frozen. Reads the
tune_* runs (which are excluded from the report tables).
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3})


def main():
    root = "results/runs"
    series = {
        "ROxford5k (tuning half)": ([0.0, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5],
                                     ["tune_max", "tune_ox_csls0.25",
                                      "tune_ox_csls0.35", "tune_ox_csls0.5",
                                      "tune_csls0.75", "tune_csls1.0",
                                      "tune_csls1.5"]),
        "RParis6k (tuning half)": ([0.0, 0.25, 0.5],
                                   ["tune_par_max", "tune_par_csls0.25",
                                    "tune_par_csls0.5"]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (title, (lams, runs)) in zip(axes, series.items()):
        for proto, style in (("easy", "-o"), ("medium", "-s"), ("hard", "-^")):
            xs, ys = [], []
            for lam, run in zip(lams, runs):
                p = os.path.join(root, run, "metrics.csv")
                if not os.path.exists(p):
                    continue
                df = pd.read_csv(p)
                m = df[df["protocol"] == proto]["mAP"]
                if len(m):
                    xs.append(lam)
                    ys.append(float(m.iloc[0]))
            ax.plot(xs, ys, style, label=proto, markersize=4)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("lambda (hubness correction strength)")
        ax.set_ylabel("mAP (tuning half)")
        ax.legend(fontsize=7)
        ax.axvline(0.5, color="grey", ls=":", lw=1)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig("results/figures/F6_csls_lambda_tuning.png", bbox_inches="tight")
    print("saved results/figures/F6_csls_lambda_tuning.png")


if __name__ == "__main__":
    main()

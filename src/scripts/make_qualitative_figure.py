#!/usr/bin/env python3
"""F5: qualitative retrieval examples, baseline vs hubness-corrected (CSLS).

For a few revisited queries: the query crop, then the top-3 retrieved
database images for max-aggregation (baseline) and for the CSLS aggregation,
with protocol tags (positive / junk / distractor).
Reads retrievals.csv produced by run_baseline --dump-topk.
"""
import argparse
import glob
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

plt.rcParams.update({"figure.dpi": 150, "font.size": 8})


def load_gnd(dataset, data_root):
    with open(os.path.join(data_root, "datasets", dataset,
                           f"gnd_{dataset}.pkl"), "rb") as f:
        d = pickle.load(f)
    return d


def crop(im, bbx):
    x0, y0, x1, y1 = [int(round(v)) for v in bbx]
    h, w = im.shape[:2] if hasattr(im, "shape") else im.size[::-1]
    return im.crop((x0, y0, x1, y1)) if isinstance(im, Image.Image) else im[y0:y1, x0:x1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="roxford5k")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--base-run", default="base_exact_roxford5k")
    ap.add_argument("--csls-run", default="csls_exact_roxford5k")
    ap.add_argument("--queries", default="all_souls_000013,balliol_000053,pitt_rivers_000055")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--out", default="results/figures/F5_qualitative_retrieval.png")
    args = ap.parse_args()

    d = load_gnd(args.dataset, args.data_root)
    imlist, qimlist, gnd = d["imlist"], d["qimlist"], d["gnd"]
    base = pd.read_csv(os.path.join(args.results_root, "runs", args.base_run,
                                    "retrievals.csv"))
    csls = pd.read_csv(os.path.join(args.results_root, "runs", args.csls_run,
                                    "retrievals.csv"))
    qnames = args.queries.split(",")
    n_rows = len(qnames)
    n_cols = 1 + 2 * args.topk
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.8 * n_rows))

    def image_path(name):
        return os.path.join(args.data_root, "datasets", args.dataset, "jpg",
                           f"{name}.jpg")

    def distractor_path(rel):
        return os.path.join(args.data_root, "datasets", "revisitop1m", "jpg", rel)

    for r, qname in enumerate(qnames):
        qi = qimlist.index(qname)
        g = gnd[qi]
        easy, hard, junk = set(g["easy"]), set(g["hard"]), set(g["junk"])
        qimg = Image.open(image_path(qname)).convert("RGB").crop(
            tuple(int(round(v)) for v in g["bbx"]))
        ax = axes[r][0] if n_rows > 1 else axes[0]
        ax.imshow(qimg)
        ax.set_title(f"query\n{qname[:18]}", fontsize=7)
        ax.axis("off")
        for c, (df, tag) in enumerate([(base, "max"), (csls, "CSLS")]):
            sub = df[df["query"] == qname].head(args.topk)
            for j, row in enumerate(sub.itertuples()):
                ax = axes[r][1 + c * args.topk + j] if n_rows > 1 else axes[1 + c * args.topk + j]
                name = row.image
                if "/" in name:
                    im = Image.open(distractor_path(name)).convert("RGB")
                    label = "distractor"
                else:
                    im = Image.open(image_path(name)).convert("RGB")
                    idx = imlist.index(name)
                    label = ("positive" if idx in easy else
                             "hard-pos" if idx in hard else
                             "junk" if idx in junk else "other")
                im.thumbnail((320, 320))
                ax.imshow(im)
                col = {"positive": "#1a7f37", "hard-pos": "#9a6700",
                       "junk": "#57606a", "distractor": "#cf222e",
                       "other": "#cf222e"}[label]
                ax.set_title(f"{tag} #{j+1}: {label} ({row.score:.3f})",
                             fontsize=6, color=col)
                ax.axis("off")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()

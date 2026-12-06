#!/usr/bin/env python3
"""Prepare the IDF (region-rarity) artifacts for the improvement aggregation.

Steps (all seeded, all frozen after preparation - no retraining of any model):
1. Train a coarse k-means codebook (k=1024) on a sample of bootstrap-day (day 0)
   region features.
2. Assign every region of the cache to its nearest codebook entry.
3. Compute df[cluster] = number of database images containing >=1 region in the
   cluster (final-state counts for the full-config run; the incremental
   simulation recomputes cumulative df per day cheaply from the assignments).

Output: data/cache/<tag>/idf.npz with centroids, clusters (image-sorted order),
df, n_images.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rris.datasets.roxford_rparis import load_revisited  # noqa: E402
from rris.query import pipeline as pl  # noqa: E402
from rris.query.aggregation import (assign_clusters,  # noqa: E402
                                    pd_factor_calc, train_codebook)
from rris.regions.store import RegionStore  # noqa: E402
from rris.seed import set_global_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["roxford5k", "rparis6k"])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--distractors", action="store_true")
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--n-train", type=int, default=100_000)
    ap.add_argument("--niter", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    set_global_seed(args.seed)

    tag = args.dataset + ("_dist" if args.distractors else "")
    cache = os.path.join(args.data_root, "cache", tag)
    out = os.path.join(cache, "idf.npz")
    if os.path.exists(out):
        print(f">> {out} already exists - skipping (delete to recompute)")
        return
    ds = load_revisited(args.dataset, args.data_root,
                        with_distractors=args.distractors)
    pipe = pl.load(RegionStore(cache), ds.db_size())
    n = pipe.X_sorted.shape[0]
    # rows are image-sorted; day per row aligns with image_ids_sorted
    days = pipe.regions["day"].to_numpy()
    # regions.csv is in region_id order; map to image-sorted order
    rows = np.argsort(pipe.regions["image_idx"].to_numpy(), kind="stable")
    day_rows = days[rows]

    boot = np.flatnonzero(day_rows == 0)
    print(f">> {tag}: {n} regions, {len(boot)} bootstrap-day rows, k={args.k}")
    centroids = train_codebook(pipe.X_sorted[boot], k=args.k,
                               n_train=args.n_train, niter=args.niter,
                               seed=args.seed)
    clusters = assign_clusters(pipe.X_sorted, centroids)
    df = pd_factor_calc(pipe.image_ids_sorted, clusters, args.k)
    n_images = ds.db_size()
    np.savez_compressed(out, centroids=centroids, clusters=clusters,
                        df=df, n_images=n_images, k=np.int64(args.k),
                        seed=np.int64(args.seed))
    print(f">> df: mean={df.mean():.1f} max={df.max()} nonzero={(df>0).sum()}/{args.k}")
    print(f">> saved {out}")


if __name__ == "__main__":
    main()

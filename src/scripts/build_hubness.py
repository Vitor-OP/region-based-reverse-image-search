#!/usr/bin/env python3
"""Precompute region hubness values r[region] for the CSLS aggregation.

r[region] = mean cosine similarity of the region descriptor to its top-k
nearest neighbours within a FROZEN anchor set: `probe` region rows sampled
deterministically from the bootstrap-day (day 0) regions. Frozen after
bootstrap: new daily regions get their r computed on the fly against the same
anchors (see run_incremental.py), so the semantics never drift and no
retraining occurs (DECISIONS.md D7).

Output: data/cache/<tag>/hubness.npz {r, probe_row_ids, k, probe_size, seed}
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rris.datasets.roxford_rparis import load_revisited  # noqa: E402
from rris.query import pipeline as pl  # noqa: E402
from rris.query.aggregation import choose_probe_rows, region_hubness  # noqa: E402
from rris.regions.store import RegionStore  # noqa: E402
from rris.seed import set_global_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["roxford5k", "rparis6k"])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--distractors", action="store_true")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--probe", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    set_global_seed(args.seed)

    tag = args.dataset + ("_dist" if args.distractors else "")
    cache = os.path.join(args.data_root, "cache", tag)
    out = os.path.join(cache, "hubness.npz")
    if os.path.exists(out):
        print(f">> {out} already exists - skipping (delete to recompute)")
        return
    ds = load_revisited(args.dataset, args.data_root,
                        with_distractors=args.distractors)
    pipe = pl.load(RegionStore(cache), ds.db_size())
    run_rows = np.argsort(pipe.regions["image_idx"].to_numpy(), kind="stable")
    day_rows = pipe.regions["day"].to_numpy()[run_rows]
    print(f">> {tag}: {pipe.X_sorted.shape[0]} regions")

    probes = choose_probe_rows(day_rows, probe_size=args.probe, seed=args.seed)
    print(f">> {len(probes)} frozen anchor rows (bootstrap day)")
    r = region_hubness(pipe.X_sorted, probes, k=args.k)
    print(f">> r: mean={r.mean():.3f} min={r.min():.3f} max={r.max():.3f}")
    out = os.path.join(cache, "hubness.npz")
    np.savez_compressed(out, r=r, probe_row_ids=probes,
                        k=np.int64(args.k), probe_size=np.int64(len(probes)),
                        seed=np.int64(args.seed))
    print(f">> saved {out}")


if __name__ == "__main__":
    main()

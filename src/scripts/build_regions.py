#!/usr/bin/env python3
"""Build the region store: images.csv, regions.csv (Selective Search), days.

Usage:
  python src/scripts/build_regions.py --dataset roxford5k --data-root data \
      [--distractors] [--max-proposals 30] [--days 30] [--first-day-frac 0.3]

Cache dir: data/cache/<dataset>[_dist]/
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rris.datasets.incremental_split import split_days  # noqa: E402
from rris.datasets.roxford_rparis import load_revisited  # noqa: E402
from rris.regions.selective_search import SSConfig, run_selective_search  # noqa: E402
from rris.regions.store import RegionStore  # noqa: E402
from rris.utils import now_utc  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["roxford5k", "rparis6k"])
    p.add_argument("--data-root", default="data")
    p.add_argument("--distractors", action="store_true",
                   help="append the revisitop1m subset to the database")
    p.add_argument("--max-side", type=int, default=400)
    p.add_argument("--max-proposals", type=int, default=30)
    p.add_argument("--min-area", type=float, default=0.01)
    p.add_argument("--max-area", type=float, default=0.95)
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--first-day-frac", type=float, default=0.3)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--reuse-from", default=None,
                   help="cache dir of the no-distractor store for the same "
                        "dataset: reuse its region rows for the shared "
                        "own-image prefix, compute SS only for distractors")
    args = p.parse_args()

    tag = args.dataset + ("_dist" if args.distractors else "")
    cache = os.path.join(args.data_root, "cache", tag)
    store = RegionStore.create(cache)

    ds = load_revisited(args.dataset, args.data_root, with_distractors=args.distractors)
    n_db = ds.db_size()
    names = ds.imlist + (ds.distractor_list or [])
    paths = [ds.db_image_path(i) for i in range(n_db)]
    print(f">> dataset {args.dataset}: {n_db} db images "
          f"(+{len(ds.distractor_list or [])} distractors)")

    store.write_images(names)

    day = split_days(n_db, n_days=args.days, first_day_frac=args.first_day_frac,
                     seed=args.seed)

    cfg = SSConfig(max_side=args.max_side, max_proposals=args.max_proposals,
                   min_area=args.min_area, max_area=args.max_area)
    t0 = time.perf_counter()
    per_image = [None] * n_db
    done = 0
    if args.reuse_from:
        src_regions = pd.read_csv(os.path.join(args.reuse_from, "regions.csv"))
        n_own = len(ds.imlist)
        assert src_regions["image_idx"].max() < n_own, \
            "source store must be the no-distractor version of the same dataset"
        for r in src_regions.itertuples():
            per_image[int(r.image_idx)] = per_image[int(r.image_idx)] or []
            per_image[int(r.image_idx)].append((int(r.x0), int(r.y0),
                                                 int(r.x1), int(r.y1)))
        done = n_own
        print(f">> reused {len(src_regions)} region rows for {n_own} own images")
    start_idx = done
    paths_todo = [ds.db_image_path(i) for i in range(start_idx, n_db)]

    # resume support: completed images are checkpointed to partial.jsonl
    import json
    partial_path = os.path.join(cache, "ss_partial.jsonl")
    already = {}
    if os.path.exists(partial_path):
        with open(partial_path) as f:
            for line in f:
                j = json.loads(line)
                already[int(j["image_idx"])] = [tuple(b) for b in j["boxes"]]
        print(f">> resuming: {len(already)} images already done")
    for img_idx, boxes in already.items():
        per_image[start_idx + img_idx] = boxes
    remaining_count = len(paths_todo) - len(already)

    partial_f = open(partial_path, "a")
    seen = 0
    todo_ids = [k for k in range(len(paths_todo)) if k not in already]
    for local_idx, boxes in run_selective_search(
            [paths_todo[k] for k in todo_ids], cfg, workers=args.workers):
        img_idx = todo_ids[local_idx]
        per_image[start_idx + img_idx] = boxes
        partial_f.write(json.dumps({"image_idx": img_idx,
                                    "boxes": [list(b) for b in boxes]}) + "\n")
        seen += 1
        if seen % 100 == 0:
            partial_f.flush()
        if seen % 250 == 0:
            el = time.perf_counter() - t0
            print(f"  SS progress {seen}/{remaining_count} images "
                  f"({el:.0f}s)", flush=True)
    partial_f.close()
    print(f"  SS done in {time.perf_counter()-t0:.0f}s", flush=True)
    os.remove(partial_path)
    elapsed = time.perf_counter() - t0
    rows = []
    region_id = 0
    for img_idx, boxes in enumerate(per_image):
        assert boxes is not None, f"missing regions for image {img_idx}"
        for (x0, y0, x1, y1) in boxes:
            rows.append((region_id, img_idx, x0, y0, x1, y1))
            region_id += 1

    regions = pd.DataFrame(rows, columns=["region_id", "image_idx",
                                          "x0", "y0", "x1", "y1"])
    regions["day"] = day[regions["image_idx"].to_numpy()]
    store.write_regions(regions)
    meta = dict(dataset=tag, n_images=n_db, n_regions=len(regions),
                ss=cfg.as_dict(), days=args.days,
                seed=args.seed, ss_seconds_elapsed=round(elapsed, 1),
                finished_utc=now_utc())
    pd.Series(meta).to_json(os.path.join(cache, "meta.json"))
    print(f">> done: {len(regions)} regions in {elapsed:.0f}s -> {cache}")


if __name__ == "__main__":
    main()

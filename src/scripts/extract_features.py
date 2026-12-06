#!/usr/bin/env python3
"""Extract frozen ResNet50 features for all regions + query crops of a cache.

Restart-safe design (imperative after repeated harness restarts):
- work is sharded by image blocks of `--shard-images` images;
- each finished shard is saved as data/cache/<tag>/shards/shard_<k>.npz and
  skipped on rerun; shards merge into feats.h5 once all are present;
- `--reuse-from <no-distractor cache>`: features for the shared region-row
  prefix are copied instead of recomputed, and its images are skipped
  entirely (only new/distractor regions are extracted).
"""
import argparse
import os
import sys
import glob
import time

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rris.datasets.roxford_rparis import load_revisited  # noqa: E402
from rris.features.extract import ResNet50Extractor, load_image  # noqa: E402
from rris.regions.store import RegionStore  # noqa: E402
from rris.utils import now_utc  # noqa: E402


def crop(im, box):
    h, w = im.shape[:2]
    x0, y0, x1, y1 = box
    x0, y0 = max(0, min(x0, w - 1)), max(0, min(y0, h - 1))
    x1, y1 = max(x0 + 1, min(x1, w)), max(y0 + 1, min(y1, h))
    return im[y0:y1, x0:x1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["roxford5k", "rparis6k"])
    p.add_argument("--data-root", default="data")
    p.add_argument("--distractors", action="store_true")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--shard-images", type=int, default=250)
    p.add_argument("--reuse-from", default=None)
    args = p.parse_args()

    tag = args.dataset + ("_dist" if args.distractors else "")
    cache = os.path.join(args.data_root, "cache", tag)
    store = RegionStore(cache)
    regions = store.read_regions()
    images = store.read_images()
    ds = load_revisited(args.dataset, args.data_root, with_distractors=args.distractors)
    names = ds.imlist + (ds.distractor_list or [])
    assert list(images["image_name"]) == names, "cache out of sync with loader"

    ext = ResNet50Extractor(batch_size=args.batch_size)
    print(f">> extractor {ext.name} on {ext.device}, {len(regions)} regions", flush=True)

    n_reused = 0
    if args.reuse_from:
        src = pd.read_csv(os.path.join(args.reuse_from, "regions.csv"))
        cols = ["region_id", "image_idx", "x0", "y0", "x1", "y1"]
        shared = len(src)
        assert shared <= len(regions)
        assert (src[cols].iloc[:shared] == regions[cols].iloc[:shared]).all().all(), \
            "region table prefix mismatch between stores"
        with h5py.File(os.path.join(args.reuse_from, "feats.h5"), "r") as f5:
            assert int(f5["region_ids"][-1]) == shared - 1, "source feats misaligned"
            feats_reused = f5["feats"][:]  # (shared, 2048) fp16, aligned by row
        n_reused = shared
        print(f">> reusing {n_reused} precomputed region features", flush=True)
    else:
        feats_reused = None

    shard_dir = os.path.join(cache, "shards")
    os.makedirs(shard_dir, exist_ok=True)
    rows_of = {int(i): g for i, g in regions.groupby("image_idx", sort=True)}
    image_ids = sorted(rows_of)
    first_todo = 0 if n_reused == 0 else int(regions.loc[n_reused, "image_idx"])
    new_image_ids = [i for i in image_ids if i >= first_todo]
    S = args.shard_images
    shard_specs = []
    for k in range(0, len(new_image_ids), S):
        shard_specs.append((k // S, new_image_ids[k:k + S]))

    t0 = time.perf_counter()
    done_new = 0
    total_new = int((regions["region_id"] >= n_reused).sum())
    for k, ids in shard_specs:
        shard_path = os.path.join(shard_dir, f"shard_{k:04d}.npz")
        if os.path.exists(shard_path):
            z = np.load(shard_path)
            done_new += len(z["ids"])
            continue
        buf_crops, buf_ids, wrote = [], [], 0
        out_ids, out_feats = [], []

        def flush():
            nonlocal buf_crops, buf_ids, wrote, out_ids, out_feats
            todo = [(i, rid) for i, rid in enumerate(buf_ids) if rid >= n_reused]
            if todo:
                f = ext.describe_batch([buf_crops[i] for i, _ in todo])
                out_ids.extend(rid for _, rid in todo)
                out_feats.append(f.astype(np.float16))
                wrote += len(todo)
            buf_crops, buf_ids = [], []

        for img_idx in ids:
            path = ds.db_image_path(img_idx)
            im = load_image(path)
            for r in rows_of[img_idx].itertuples():
                buf_crops.append(crop(im, (int(r.x0), int(r.y0), int(r.x1), int(r.y1))))
                buf_ids.append(int(r.region_id))
            if len(buf_crops) >= args.batch_size * 4:
                flush()
        flush()
        feats = (np.concatenate(out_feats, axis=0) if out_feats
                 else np.zeros((0, 2048), np.float16))
        tmp = shard_path + ".tmp.npz"
        np.savez(tmp, ids=np.asarray(out_ids, dtype=np.int64), feats=feats)
        os.replace(tmp, shard_path)
        done_new += wrote
        el = time.perf_counter() - t0
        print(f"  feats {done_new}/{total_new} new regions, shard {k}, "
              f"{el:.0f}s ({done_new/max(el,1):.1f}/s)", flush=True)

    # merge: reused prefix + all shards (in region_id order)
    print(f">> merging shards into feats.h5", flush=True)
    all_ids = regions["region_id"].to_numpy()
    feats_out = np.empty((len(regions), 2048), dtype=np.float16)
    if n_reused:
        feats_out[:n_reused] = feats_reused
    covered = 0
    for shard_path in sorted(glob.glob(os.path.join(shard_dir, "shard_*.npz"))):
        z = np.load(shard_path)
        feats_out[z["ids"]] = z["feats"]
        covered += len(z["ids"])
    assert covered == total_new, \
        f"shards cover {covered} of {total_new} new regions - rerun to complete"
    store.write_feats(all_ids, feats_out)

    # ---- query crops ----
    qcrops, qnames = [], []
    for qi, q in enumerate(ds.gnd):
        qcrops.append(crop(load_image(ds.query_image_path(qi)), q.bbx))
        qnames.append(q.name)
    qf = ext.describe_batch(qcrops)
    store.write_query_feats(qnames, qf)

    el = time.perf_counter() - t0
    pd.Series(dict(extractor=ext.name, n_regions=len(regions), n_reused=n_reused,
                   n_queries=len(qnames), extraction_seconds=round(el, 1),
                   finished_utc=now_utc())).to_json(
        os.path.join(cache, "extract_meta.json"))
    print(f">> done in {el:.0f}s ({len(qnames)} query crops)", flush=True)


if __name__ == "__main__":
    main()

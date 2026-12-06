#!/usr/bin/env python3
"""Search + evaluation runner (baseline, improvement, ablations).

Examples:
  # exact baseline, max aggregation:
  python src/scripts/run_baseline.py --dataset roxford5k --distractors \
      --index flat --aggregation max --run-id base_roxford

  # LSH ANN baseline:
  python src/scripts/run_baseline.py --dataset roxford5k --distractors \
      --index lsh --nbits 512 --probe 12 --ann-topk 500 --run-id lsh512_roxford

  # improvement (rarity-weighted aggregation, beta=1):
  python src/scripts/run_baseline.py --dataset roxford5k --distractors \
      --index flat --aggregation idf --beta 1.0 --run-id idf_roxford
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rris.datasets.roxford_rparis import load_revisited  # noqa: E402
from rris.eval.protocol import (build_protocol_gnd, compute_map,  # noqa: E402
                                recall_at_k)
from rris.query import pipeline as pl  # noqa: E402
from rris.regions.store import RegionStore  # noqa: E402
from rris.seed import set_global_seed  # noqa: E402
from rris.utils import RunLogger  # noqa: E402


def protocol_metrics(ds, ranks, protocols=("easy", "medium", "hard")):
    rows, per_query = [], []
    for proto in protocols:
        g = build_protocol_gnd(ds.gnd, proto)
        map_, pr, nempty = compute_map(ranks, g, kappas=(1, 5, 10))
        # recall over the union of easy+hard positives (junk ignored)
        pos_sets = [set(ds.gnd[i].ok + ds.gnd[i].hard) for i in range(len(ds.gnd))]
        # recall@k evaluated in ranked order; junk in top-k simply wastes slots
        positives = [np.array(sorted(s)) for s in pos_sets]
        rec = recall_at_k(ranks, positives, ks=(5, 10, 100))
        rows.append(dict(protocol=proto, mAP=map_ * 100, mp1=pr[0] * 100,
                         mp5=pr[1] * 100, mp10=pr[2] * 100,
                         recall5=rec[0] * 100, recall10=rec[1] * 100,
                         recall100=rec[2] * 100))
    return rows


def parse_query_indices(spec: str, nq: int) -> np.ndarray:
    if spec in ("all", "*"):
        return np.arange(nq)
    if "," in spec:
        return np.array([int(v) for v in spec.split(",")])
    if "-" in spec:
        a, b = spec.split("-")
        return np.arange(int(a), int(b) + 1)
    return np.array([int(spec)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["roxford5k", "rparis6k"])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--distractors", action="store_true")
    ap.add_argument("--results-root", default="results/runs")
    ap.add_argument("--run-id", required=True)
    # index
    ap.add_argument("--index", default="flat", choices=["flat", "lsh", "hnsw"])
    ap.add_argument("--nbits", type=int, default=512, help="LSH code length")
    ap.add_argument("--probe", type=int, default=None,
                    help="LSH nflip (multiprobe) or HNSW efSearch")
    ap.add_argument("--hnsw-m", type=int, default=32)
    ap.add_argument("--ann-topk", type=int, default=500)
    # aggregation
    ap.add_argument("--aggregation", default="max",
                    choices=["max", "idf", "support", "csls"])
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--support-topk", type=int, default=2,
                    help="support aggregation: mean over the top-m regions")
    ap.add_argument("--csls-lam", type=float, default=1.0,
                    help="hubness-correction strength lambda")
    ap.add_argument("--csls-k", type=int, default=10)
    ap.add_argument("--csls-probe", type=int, default=8192)
    ap.add_argument("--df-floor", type=int, default=3)
    ap.add_argument("--k-codebook", type=int, default=1024)
    ap.add_argument("--whole-image", action="store_true",
                    help="ablation: index only whole-image descriptors")
    ap.add_argument("--dump-topk", type=int, default=0,
                    help="write per-query top-N retrievals to retrievals.csv")
    ap.add_argument("--query-indices", default="all",
                    help="'all', 'a-b' (inclusive range), or 'a,b,c'")
    ap.add_argument("--protocols", nargs="+", default=["easy", "medium", "hard"])
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    set_global_seed(args.seed)
    tag = args.dataset + ("_dist" if args.distractors else "")
    cfg = vars(args).copy()

    ds = load_revisited(args.dataset, args.data_root,
                        with_distractors=args.distractors)
    store = RegionStore(os.path.join(args.data_root, "cache", tag))
    run = RunLogger(args.results_root, args.run_id, cfg)
    run.log(f"run {args.run_id}: dataset={tag} db={ds.db_size()} "
            f"index={args.index} aggregation={args.aggregation}")

    pipe = pl.load(store, ds.db_size())
    run.log(f"regions: {pipe.X_sorted.shape[0]}, dim {pipe.X_sorted.shape[1]}, "
            f"queries {pipe.Q.shape[0]}")

    restrict = None
    if args.whole_image:
        restrict = pl.whole_image_rows(pipe.regions)
        run.log(f"whole-image ablation: {len(restrict)} descriptors")

    weights = None
    shift = None
    if args.aggregation == "idf":
        idf_path = os.path.join(args.data_root, "cache", tag, "idf.npz")
        run.log(f"loading idf state {idf_path}")
        z = np.load(idf_path, allow_pickle=True)
        df = z["df"]
        n_images = int(z["n_images"])
        clusters_sorted = z["clusters"]  # image-sorted order
        from rris.query.aggregation import IDFState
        idf = IDFState(k=len(df), df=df, n_images=n_images)
        w = idf.weights(beta=args.beta, df_floor=args.df_floor)
        weights = w[clusters_sorted]
        if restrict is not None:
            weights = weights[restrict]
        run.log(f"idf: n_images={n_images} beta={args.beta} "
                f"weight range [{w.min():.2f}, {w.max():.2f}]")

    if args.aggregation == "csls":
        from rris.query.aggregation import choose_probe_rows, region_hubness
        hpath = os.path.join(args.data_root, "cache", tag, "hubness.npz")
        if os.path.exists(hpath):
            z = np.load(hpath)
            run.log(f"loading cached hubness {hpath}")
            shift = args.csls_lam * z["r"]
            assert z["k"] == args.csls_k and int(z["probe_size"]) >= 1
        else:
            run.log("computing region hubness on the fly")
            rows_all = np.argsort(pipe.regions["image_idx"].to_numpy(), kind="stable")
            day_rows = pipe.regions["day"].to_numpy()[rows_all]
            probes = choose_probe_rows(day_rows, probe_size=args.csls_probe,
                                       seed=1234)
            r = region_hubness(pipe.X_sorted, probes, k=args.csls_k)
            shift = args.csls_lam * r
        if restrict is not None:
            shift = shift[restrict]
        run.log(f"csls: lambda={args.csls_lam} k={args.csls_k} "
                f"shift mean {shift.mean():.3f}")

    if args.index == "flat":
        t0 = time.perf_counter()
        scores = pl.exact_image_scores(pipe, weights, restrict,
                                       support_topk=(args.support_topk
                                                     if args.aggregation == "support" else 1),
                                       region_shift=shift)
        run.log(f"exact search+aggregation: {time.perf_counter()-t0:.1f}s")
        lat_mean = (time.perf_counter() - t0) * 1000 / pipe.Q.shape[0]
    else:
        from rris.index import ann
        X = pipe.X_sorted if restrict is None else pipe.X_sorted[restrict]
        t0 = time.perf_counter()
        idx = ann.build(args.index, X.shape[1],
                       nbits=args.nbits, m=args.hnsw_m)
        n_add, t_add = idx.add(X)
        build_s = time.perf_counter() - t0
        run.log(f"{args.index} built: {n_add} vecs in {build_s:.1f}s "
                f"(faiss add {t_add:.1f}s)")
        scores, lats = pl.ann_image_scores(
            idx.search, pipe, args.ann_topk, weights, restrict,
            probe=args.probe, region_shift_image_sorted=shift)
        lat_mean = float(np.mean(lats))
        run.log(f"ANN queries: mean {lat_mean:.2f} ms "
                f"(median {np.median(lats):.2f}, max {lats.max():.2f})")

    ranks = pl.rank_from_scores(scores)
    qsel = parse_query_indices(args.query_indices, pipe.Q.shape[0])
    run.log(f"queries used: {len(qsel)}/{pipe.Q.shape[0]} ({args.query_indices})")

    class _SubDS:
        pass
    sub_ds = _SubDS()
    sub_ds.gnd = [ds.gnd[i] for i in qsel]
    sub_ds.imlist = ds.imlist
    sub_ds.distractor_list = ds.distractor_list
    rows = protocol_metrics(sub_ds, ranks[:, qsel], protocols=args.protocols)
    rows_run = [dict(run_id=args.run_id, dataset=tag, index=args.index,
                     nbits=args.nbits, probe=args.probe, hnsw_m=args.hnsw_m,
                     ann_topk=args.ann_topk, aggregation=args.aggregation,
                     beta=args.beta, support_topk=(args.support_topk
                                                   if args.aggregation == "support" else 1),
                     whole_image=args.whole_image,
                     db_size=ds.db_size(), n_regions=(pipe.X_sorted.shape[0]
                                                       if restrict is None else len(restrict)),
                     latency_ms=round(lat_mean, 3), **r) for r in rows]
    run.save_csv("metrics.csv", rows_run)
    table = {r["protocol"]: round(r["mAP"], 2) for r in rows_run}
    run.log(f"mAP: {table}")
    run.save_json("summary.json", {"mAP": table,
                                  "config": cfg})

    if args.dump_topk > 0:
        names = ds.imlist + (ds.distractor_list or [])
        recs = []
        order = np.argsort(-scores, axis=0, kind="stable")[:args.dump_topk]
        for col, qi in enumerate(qsel):
            q = ds.gnd[qi]
            for rk, img_idx in enumerate(order[:, col]):
                recs.append(dict(query=q.name, rank=rk + 1,
                                 image=names[int(img_idx)],
                                 score=float(scores[int(img_idx), col])))
        run.save_csv("retrievals.csv", recs)
    run.save_log()
    print("OK", args.run_id)


if __name__ == "__main__":
    main()

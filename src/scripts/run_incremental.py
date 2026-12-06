#!/usr/bin/env python3
"""Incremental-additions simulation (hypothetical daily arrivals).

For each simulated day d = 0..D-1:
- the day's region features are *added* to the FAISS index (no rebuild);
  add time is measured (ANN index maintenance cost, constraint 3/5);
- retrieval quality (mAP E/M/H, recall) is evaluated on the database state
  `day <= d` using exact region similarities precomputed once (identical
  semantics: same features, same aggregation, ranking restricted to images
  added so far);
- if --aggregation idf: the IDF state is updated from the day's arrivals only
  (df counts grow incrementally, weights recomputed - no retraining).

At the end, a from-scratch rebuild of the full index is timed and compared
to the sum of incremental adds.

Outputs (results/runs/<run_id>/): incremental_cost.csv, incremental_eval.csv,
rebuild_vs_incremental.csv.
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
from rris.index import ann  # noqa: E402
from rris.query import pipeline as pl  # noqa: E402
from rris.query.aggregation import (Aggregator, IDFState, choose_probe_rows,  # noqa: E402
                                    pd_factor_calc, region_hubness,
                                    train_codebook, assign_clusters)
from rris.regions.store import RegionStore  # noqa: E402
from rris.seed import set_global_seed  # noqa: E402
from rris.utils import RunLogger  # noqa: E402

PROTOCOLS = ("easy", "medium", "hard")


def eval_day(ds, scores, protocols=PROTOCOLS):
    """Scores: (db_size, nq); unadded images must be -inf."""
    ranks = np.argsort(-scores, axis=0, kind="stable")
    rows = []
    for proto in protocols:
        g = build_protocol_gnd(ds.gnd, proto)
        map_, pr, _ = compute_map(ranks, g, kappas=(1, 5, 10))
        positives = [np.array(sorted(set(ds.gnd[i].ok + ds.gnd[i].hard)))
                     for i in range(len(ds.gnd))]
        rec = recall_at_k(ranks, positives, ks=(10,))
        rows.append(dict(protocol=proto, mAP=map_ * 100, mp5=pr[1] * 100,
                         recall10=rec[0] * 100))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["roxford5k", "rparis6k"])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--distractors", action="store_true")
    ap.add_argument("--results-root", default="results/runs")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--index", default="lsh", choices=["flat", "lsh", "hnsw"])
    ap.add_argument("--nbits", type=int, default=512)
    ap.add_argument("--hnsw-m", type=int, default=32)
    ap.add_argument("--aggregation", default="max", choices=["max", "idf", "csls"])
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--df-floor", type=int, default=3)
    ap.add_argument("--k-codebook", type=int, default=1024)
    ap.add_argument("--csls-lam", type=float, default=0.75)
    ap.add_argument("--csls-k", type=int, default=10)
    ap.add_argument("--csls-probe", type=int, default=8192)
    ap.add_argument("--ann-latency-days", default="1,8,15,22,29",
                    help="comma days at which ANN query latency is sampled")
    ap.add_argument("--ann-topk", type=int, default=500)
    ap.add_argument("--probe", type=int, default=None)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    set_global_seed(args.seed)

    tag = args.dataset + ("_dist" if args.distractors else "")
    ds = load_revisited(args.dataset, args.data_root,
                        with_distractors=args.distractors)
    store = RegionStore(os.path.join(args.data_root, "cache", tag))
    run = RunLogger(args.results_root, args.run_id, vars(args).copy())
    run.log(f"incremental sim on {tag}, index={args.index}, agg={args.aggregation}")

    pipe = pl.load(store, ds.db_size())
    n_regions, dim = pipe.X_sorted.shape
    region_day = pipe.regions["day"].to_numpy()[
        np.argsort(pipe.regions["image_idx"].to_numpy(), kind="stable")]
    image_day = np.zeros(pipe.db_size, dtype=np.int32)
    # image day == day of any of its regions (all regions of an image share day)
    image_day[pipe.image_ids_sorted] = region_day
    n_days = int(region_day.max()) + 1
    run.log(f"{n_regions} regions, {pipe.db_size} images, {n_days} days")

    # exact region x query similarity, computed once; day views aggregate it
    t0 = time.perf_counter()
    R = pipe.X_sorted @ pipe.Q.T
    run.log(f"region-query sims in {time.perf_counter()-t0:.0f}s, shape {R.shape}")

    agg = Aggregator(pipe.image_ids_sorted, pipe.db_size)
    starts = agg.starts
    imgs = agg.imgs

    idf_state, clusters = None, None
    if args.aggregation == "idf":
        boot_rows = np.flatnonzero(region_day == 0)
        run.log(f"training frozen codebook on {len(boot_rows)} bootstrap rows")
        centroids = train_codebook(pipe.X_sorted[boot_rows], k=args.k_codebook,
                                   seed=args.seed)
        clusters = assign_clusters(pipe.X_sorted, centroids)
        idf_state = IDFState(k=args.k_codebook)

    probes = None
    r_all = None
    if args.aggregation == "csls":
        probes = choose_probe_rows(region_day, probe_size=args.csls_probe,
                                   seed=1234)
        r_all = np.zeros(n_regions, dtype=np.float32)
        run.log(f"csls: {len(probes)} frozen anchors, k={args.csls_k}, "
                f"lambda={args.csls_lam}")

    index = ann.build(args.index, dim, nbits=args.nbits, m=args.hnsw_m)
    latency_probe_days = {int(d) for d in args.ann_latency_days.split(",") if d.strip()}

    cost_rows, eval_rows = [], []
    added_rows = np.zeros(0, dtype=bool)
    incremental_add_total = 0.0
    for d in range(n_days):
        sel = np.flatnonzero(region_day == d)
        t_add0 = time.perf_counter()
        n_add, t_faiss = index.add(pipe.X_sorted[sel])
        add_s = time.perf_counter() - t_add0
        incremental_add_total += add_s

        if idf_state is not None:
            # df grows with the day's *images*
            idf_state.add_images(pipe.image_ids_sorted[sel], clusters[sel])
            w = idf_state.weights(beta=args.beta, df_floor=args.df_floor)
            region_w = w[clusters]
            day_scores = R * region_w[:, None]
        elif args.aggregation == "csls":
            # hubness of the day's regions against the frozen anchors,
            # computed at ingest time and never touched again
            r_all[sel] = region_hubness(pipe.X_sorted, probes,
                                        k=args.csls_k, row_ids=sel)
            day_scores = R - (args.csls_lam * r_all)[:, None]
        else:
            day_scores = R

        # database state after day d: only images (and their regions) with
        # day <= d participate in the ranking; rows are image-sorted so the
        # active subset is a union of whole contiguous groups.
        active = region_day <= d
        rs = day_scores[active]
        scores = np.full((pipe.db_size, pipe.Q.shape[0]), -np.inf, dtype=np.float32)
        counts = np.add.reduceat(active.astype(np.int32), starts)
        present = counts > 0
        if rs.shape[0]:
            starts_active = np.concatenate([[0], np.cumsum(counts)[:-1]])[present]
            gsub = np.maximum.reduceat(rs, starts_active)
            scores[imgs[present], :] = gsub

        rows = eval_day(ds, scores)
        db_now = int((image_day <= d).sum())
        eval_rows += [dict(day=d, db_size=db_now, **r) for r in rows]
        cost_rows.append(dict(day=d, db_size=db_now,
                              images_added=int((image_day == d).sum()),
                              regions_added=len(sel),
                              ann_add_seconds=round(add_s, 4)))
        run.log(f"day {d}: +{len(sel)} regions -> db {db_now} images, "
                f"add {add_s:.2f}s "
                f"mAP " + ", ".join(f"{r['protocol']}: {r['mAP']:.2f}" for r in rows))
        if d in latency_probe_days and sel.size:
            lat = []
            sub_index = ann.build(args.index, dim, nbits=args.nbits, m=args.hnsw_m)
            sub_index.add(pipe.X_sorted[region_day <= d])
            for qi in range(pipe.Q.shape[0]):
                t1 = time.perf_counter()
                sub_index.search(np.ascontiguousarray(pipe.Q[qi:qi+1]), args.ann_topk,
                                 probe=args.probe)
                lat.append((time.perf_counter() - t1) * 1e3)
            cost_rows[-1]["ann_query_ms_mean"] = round(float(np.mean(lat)), 3)
            cost_rows[-1]["ann_query_ms_median"] = round(float(np.median(lat)), 3)
            run.log(f"  ANN latency at day {d}: {np.mean(lat):.2f} ms/query")
            del sub_index

    # from-scratch rebuild timing
    t0 = time.perf_counter()
    rebuild = ann.build(args.index, dim, nbits=args.nbits, m=args.hnsw_m)
    rebuild.add(pipe.X_sorted)
    rebuild_s = time.perf_counter() - t0
    compare = [dict(index=args.index, n_regions=n_regions,
                    incremental_total_seconds=round(incremental_add_total, 2),
                    rebuild_from_scratch_seconds=round(rebuild_s, 2),
                    ratio_rebuild_incremental=round(rebuild_s / max(incremental_add_total, 1e-9), 2))]
    run.log(f"incremental adds total {incremental_add_total:.1f}s vs rebuild {rebuild_s:.1f}s")

    run.save_csv("incremental_cost.csv", cost_rows)
    run.save_csv("incremental_eval.csv", eval_rows)
    run.save_csv("rebuild_vs_incremental.csv", compare)
    run.save_log()
    print("OK", args.run_id)


if __name__ == "__main__":
    main()

"""End-to-end query pipeline: region store + index + aggregation -> rankings.

Exact search path: regions are stored image-sorted, so a single
np.maximum.reduceat aggregates all regions of an image at once. The full
region x query similarity matrix for a query batch fits in RAM
(~n_regions x n_queries floats), no blocking needed.
"""
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from ..regions.store import RegionStore
from .aggregation import Aggregator


@dataclass
class LoadedPipeline:
    regions: pd.DataFrame            # region table (region_id, image_idx, boxes, day)
    region_ids: np.ndarray            # (N,) features correspond 1:1
    feats: np.ndarray                 # (N, D) float32, L2-normalized
    image_ids_sorted: np.ndarray      # image idx per region, image-sorted rows
    X_sorted: np.ndarray              # feats in image-sorted row order
    db_size: int
    query_names: List[str]
    Q: np.ndarray                      # (nq, D)


def load(store: RegionStore, dataset_db_size: int) -> LoadedPipeline:
    regions = store.read_regions()
    qnames, Q = store.read_query_feats()
    image_ids = regions["image_idx"].to_numpy()
    # image-sorted row order; features are read directly in this order
    # (memory: only the final float32 array + one read chunk are resident)
    perm = np.argsort(image_ids, kind="stable")
    X_sorted = store.read_feats_permuted(perm)
    assert X_sorted.shape[0] == len(regions), "feature store out of sync"
    return LoadedPipeline(regions=regions,
                          region_ids=regions["region_id"].to_numpy(),
                          feats=X_sorted,  # kept for API compat: same array
                          image_ids_sorted=image_ids[perm],
                          X_sorted=X_sorted,
                          db_size=dataset_db_size, query_names=qnames, Q=Q)


def whole_image_rows(regions: pd.DataFrame) -> np.ndarray:
    """Rows of regions that cover a full image (x0=y0=0)."""
    return np.flatnonzero((regions["x0"].to_numpy() == 0) &
                          (regions["y0"].to_numpy() == 0))


def exact_image_scores(pipe: LoadedPipeline,
                       region_weights: Optional[np.ndarray] = None,
                       restrict_sorted_rows: Optional[np.ndarray] = None,
                       query_batch: int = 8,
                       support_topk: int = 1,
                       region_shift: Optional[np.ndarray] = None) -> np.ndarray:
    """Exact region search + aggregation -> (db_size, nq) image scores.

    `restrict_sorted_rows` indexes into the image-sorted row order (e.g. only
    whole-image regions). `region_weights` is indexed the same way and
    multiplied into region similarities; `region_shift` (same indexing,
    typically lambda * hubness) is subtracted, before aggregation.
    """
    X = pipe.X_sorted if restrict_sorted_rows is None else pipe.X_sorted[restrict_sorted_rows]
    imgs = pipe.image_ids_sorted if restrict_sorted_rows is None \
        else pipe.image_ids_sorted[restrict_sorted_rows]
    w = region_weights if region_weights is None else \
        (region_weights if restrict_sorted_rows is None else region_weights[restrict_sorted_rows])
    sh = region_shift if region_shift is None else \
        (region_shift if restrict_sorted_rows is None else region_shift[restrict_sorted_rows])
    agg = Aggregator(imgs, pipe.db_size, support_topk=support_topk)
    scores = np.full((pipe.db_size, pipe.Q.shape[0]), -np.inf, dtype=np.float64)
    if support_topk <= 1:  # vectorized max-aggregation over query batches
        for qlo in range(0, pipe.Q.shape[0], query_batch):
            Qb = np.ascontiguousarray(pipe.Q[qlo:qlo + query_batch])
            rs = X @ Qb.T
            if w is not None:
                rs *= w[:, None]
            if sh is not None:
                rs -= sh[:, None]
            g = np.maximum.reduceat(rs, agg.starts)
            scores[agg.imgs, qlo:qlo + Qb.shape[0]] = g
    else:  # support aggregation needs per-query descending order
        for qi in range(pipe.Q.shape[0]):
            q = np.ascontiguousarray(pipe.Q[qi])
            rs = X @ q
            if w is not None:
                rs = rs * w
            if sh is not None:
                rs = rs - sh
            scores[:, qi] = agg._topk_mean_per_image(rs)
    return scores


def agg_n_images(pipe: LoadedPipeline) -> int:
    return pipe.db_size


def ann_image_scores(index_search, pipe: LoadedPipeline, topk: int,
                     region_weights_image_sorted: Optional[np.ndarray],
                     restrict_sorted_rows: Optional[np.ndarray] = None,
                     probe: Optional[int] = None,
                     region_shift_image_sorted: Optional[np.ndarray] = None):
    """ANN search + aggregation. Returns (scores, latencies_ms).

    `index_search(q, k, probe)` is a search callable (e.g. faiss wrapper's
    bound .search). The index must already contain the (possibly restricted)
    region features, in the same row order as the image-sorted store.
    """
    imgs = pipe.image_ids_sorted if restrict_sorted_rows is None \
        else pipe.image_ids_sorted[restrict_sorted_rows]
    agg = Aggregator(imgs, pipe.db_size)
    nq = pipe.Q.shape[0]
    scores = np.full((pipe.db_size, nq), -np.inf, dtype=np.float64)
    lat = np.empty(nq)
    for qi in range(nq):
        q = np.ascontiguousarray(pipe.Q[qi:qi + 1])
        t0 = time.perf_counter()
        sim, rows = index_search(q, topk, probe=probe)
        lat[qi] = (time.perf_counter() - t0) * 1e3
        rows = rows[0][rows[0] >= 0]
        s = sim[0][:len(rows)]
        img_hits = imgs[rows]
        sel = rows if restrict_sorted_rows is None else restrict_sorted_rows[rows]
        if region_weights_image_sorted is not None:
            s = s * region_weights_image_sorted[sel]
        if region_shift_image_sorted is not None:
            s = s - region_shift_image_sorted[sel]
        np.maximum.at(scores[:, qi], img_hits, s)
    return scores, lat


def rank_from_scores(scores: np.ndarray) -> np.ndarray:
    """scores (db_size, nq) -> zero-based ranked image ids (db_size, nq)."""
    return np.argsort(-scores, axis=0, kind="stable")

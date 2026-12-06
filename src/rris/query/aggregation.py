"""Region-to-image score aggregation (ranking time).

Baseline (B): max aggregation - score(image) = max cosine(q, region) over the
image's regions. Standard for crop queries ("partial match is decided by the
single best-matching region").

Improvement (axis: partial-match score aggregation): rarity-weighted max.
score(image) = max over regions r of  [ cos(q, r) * idf(c(r))**beta ]
where c(r) is a coarse visual cluster of region r (frozen k-means codebook,
see DECISIONS.md), idf(c) = log((N+1)/(df(c)+1)) + 1, df(c) = number of
indexed images containing at least one region in cluster c, N = number of
indexed images, beta in [0, 1] (beta=0 reduces to the baseline).
Intuition: a query region matching a *rare* database region (distinctive
detail - logo analogue) should count more than a match to a *ubiquitous*
region (sky, pavement, generic facade), which otherwise dominates max
similarity. df/N update incrementally as images are added - the aggregation
adapts to daily additions without retraining and without rebuilding anything.

Everything operates on the same region features and the same ANN index; only
the final ranking stage changes, so baseline vs improvement is an exact
like-for-like comparison.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def per_image_offsets(region_image_ids: np.ndarray, n_images: int) -> Tuple[np.ndarray, np.ndarray]:
    """Regions must be sorted by image id. Returns (valid_image_ids, group_starts)."""
    starts = np.flatnonzero(np.r_[True, region_image_ids[1:] != region_image_ids[:-1]])
    imgs = region_image_ids[starts]
    return imgs, starts


def exact_search(X: np.ndarray, Q: np.ndarray, batch_queries: int = 32) -> np.ndarray:
    """Full similarity matrix region x query, in float32 blocks."""
    n = X.shape[0]
    sims = np.empty((n, Q.shape[0]), dtype=np.float32)
    for i in range(0, Q.shape[0], batch_queries):
        sims[:, i:i + batch_queries] = X @ Q[i:i + batch_queries].T
    return sims


class Aggregator:
    """Aggregate region similarities into per-image scores."""

    def __init__(self, region_image_ids: np.ndarray, n_images: int,
                 support_topk: int = 1):
        order = np.argsort(region_image_ids, kind="stable")
        self.order = order
        self.image_ids_sorted = region_image_ids[order]
        self.n_images = n_images
        self.imgs, self.starts = per_image_offsets(self.image_ids_sorted, n_images)
        self.support_topk = int(support_topk)
        self.group_sizes = np.add.reduceat(
            np.ones(len(self.image_ids_sorted), dtype=np.int32), self.starts)

    def _max_per_image(self, region_scores: np.ndarray) -> np.ndarray:
        """region_scores aligned with self.order."""
        grouped = np.maximum.reduceat(region_scores, self.starts)
        out = np.full(self.n_images, -np.inf, dtype=np.float64)
        out[self.imgs] = grouped
        return out

    def _topk_mean_per_image(self, region_scores: np.ndarray) -> np.ndarray:
        """Mean of the top-`support_topk` region scores per image.

        support_topk=1 reduces to max. Regions sorted descending; the
        first m hits of each image in that order are its m best matches
        (partial-match evidence supported by several regions).
        """
        k = self.support_topk
        order = np.argsort(-region_scores, kind="stable")
        seq = self.image_ids_sorted[order]
        val = region_scores[order]
        sums = np.zeros(self.n_images, dtype=np.float64)
        cnt = np.zeros(self.n_images, dtype=np.int32)
        alive = np.ones(len(seq), dtype=bool)
        for j in range(k):
            sm = seq[alive]
            vm = val[alive]
            if len(sm) == 0:
                break
            # positions of the FIRST alive occurrence of each image id
            # (ids interleave in score order, so np.unique is required)
            uidx = np.unique(sm, return_index=True)[1]
            sums[sm[uidx]] += vm[uidx]
            cnt[sm[uidx]] += 1
            idx_alive = np.flatnonzero(alive)
            alive[idx_alive[uidx]] = False
        out = np.full(self.n_images, -np.inf, dtype=np.float64)
        has = cnt > 0
        out[has] = sums[has] / cnt[has]
        return out

    def scores_exact(self, X_sorted: np.ndarray, q: np.ndarray,
                     region_weights: Optional[np.ndarray] = None) -> np.ndarray:
        """Region sims via full dot product (sorted by image)."""
        rs = X_sorted @ q  # (n_regions,)
        if region_weights is not None:
            rs = rs * region_weights
        if self.support_topk <= 1:
            return self._max_per_image(rs)
        return self._topk_mean_per_image(rs)

    def scores_ann(self, region_rows: np.ndarray, sims: np.ndarray,
                   region_weights: Optional[np.ndarray] = None) -> np.ndarray:
        """Aggregate a sparse hit list: region_rows index into sorted stores.

        Sparse hit lists cannot deliver per-image support reliably (a miss
        of one of an image's top regions is indistinguishable from absence),
        so ANN aggregation always falls back to max (support_topk=1).
        """
        out = np.full(self.n_images, -np.inf, dtype=np.float64)
        if region_weights is not None:
            sims = sims * region_weights[region_rows]
        imgs = self.image_ids_sorted[region_rows]
        np.maximum.at(out, imgs, sims)
        return out


# --------------------------------------------------------------------------
# Improvement: region-hubness-corrected aggregation (CSLS-style)
# --------------------------------------------------------------------------
def choose_probe_rows(day_rows: np.ndarray, probe_size: int = 8192,
                      seed: int = 1234) -> np.ndarray:
    """Deterministic anchor set: `probe_size` rows sampled from the
    bootstrap-day (day 0) region rows; frozen afterwards (DECISIONS.md D7)."""
    rng = np.random.RandomState(seed)
    boot = np.flatnonzero(day_rows == 0)
    size = min(probe_size, len(boot))
    return rng.choice(boot, size=size, replace=False)


def region_hubness(X: np.ndarray, probe_row_ids: np.ndarray, k: int = 10,
                   block: int = 20_000, row_ids: np.ndarray = None) -> np.ndarray:
    """r[region] = mean cosine of the region to its top-k anchor neighbours.

    Continuously measures how 'promiscuous' a region is (match-hub regions -
    Pavement, sky, generic facades - have high r). Computed only against the
    frozen anchor set: incrementally computable for new regions without
    touching existing values (constraint 3 friendly).

    `row_ids` restricts the computation to a subset of rows of X (used for
    incremental day batches); the returned array aligns with `row_ids`.
    """
    P = np.ascontiguousarray(X[probe_row_ids])
    targets = np.arange(X.shape[0]) if row_ids is None else row_ids
    r = np.empty(len(targets), dtype=np.float32)
    for i in range(0, len(targets), block):
        sel = targets[i:i + block]
        sims = X[sel] @ P.T
        top = np.partition(sims, -k, axis=1)[:, -k:]
        r[i:i + block] = top.mean(1)
    return r


# --------------------------------------------------------------------------
# Frozen codebook + rarity (IDF) weights (negative-result variant, kept for
# the report; see DECISIONS.md D7)
# --------------------------------------------------------------------------

def train_codebook(X: np.ndarray, k: int = 1024, n_train: int = 100_000,
                   niter: int = 20, seed: int = 1234,
                   device: Optional[str] = None) -> np.ndarray:
    """Frozen k-means codebook over a sample of *bootstrap-day* regions.

    Frozen after bootstrap (documented in DECISIONS.md): later days only
    assign to it, no retraining (constraint 4: this is index bookkeeping,
    not model training - see README discussion).
    """
    import faiss

    rng = np.random.RandomState(seed)
    n_train = min(n_train, X.shape[0])
    sel = rng.choice(X.shape[0], size=n_train, replace=False)
    Xs = np.ascontiguousarray(X[sel])
    # flip sign: faiss kmeans minimizes L2; with L2-normalized rows this
    # still ranks neighbors identically to cosine.
    km = faiss.Kmeans(X.shape[1], k, niter=niter, seed=seed, verbose=False,
                      max_points_per_centroid=4096)
    km.train(Xs)
    return km.centroids.view(np.float32).reshape(k, X.shape[1])


def assign_clusters(X: np.ndarray, centroids: np.ndarray,
                    device: Optional[str] = None,
                    chunk: int = 200_000) -> np.ndarray:
    """Assign every region to its nearest (max-cosine) centroid."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    C = torch.from_numpy(centroids).to(device)
    Cn = torch.nn.functional.normalize(C, dim=1)
    out = np.empty(X.shape[0], dtype=np.int32)
    with torch.inference_mode():
        for i in range(0, X.shape[0], chunk):
            x = torch.from_numpy(X[i:i + chunk]).to(device)
            xn = torch.nn.functional.normalize(x, dim=1)
            out[i:i + chunk] = (xn @ Cn.T).argmax(dim=1).cpu().numpy()
    return out


@dataclass
class IDFState:
    """Incremental document frequencies: df[cluster] = #images with >=1 region there."""
    k: int
    df: np.ndarray = None
    n_images: int = 0

    def __post_init__(self):
        if self.df is None:
            self.df = np.zeros(self.k, dtype=np.int64)

    def add_images(self, image_ids: np.ndarray, clusters: np.ndarray) -> None:
        """image_ids: image id per region; clusters: cluster id per region."""
        self.df += pd_factor_calc(image_ids, clusters, self.k)
        self.n_images += len(np.unique(image_ids))

    def weights(self, beta: float = 1.0,
                df_floor: int = 3) -> np.ndarray:
        """Region-level weight lookup: weight per *cluster*, caller broadcasts.

        df_floor avoids extreme weights for clusters seen in fewer than
        df_floor images (noise-dominated rare clusters).
        """
        dfc = np.maximum(self.df, df_floor)
        idf = np.log((self.n_images + 1.0) / (dfc + 1.0)) + 1.0
        return idf.astype(np.float32) ** beta

    def cluster_weights_per_region(self, region_clusters: np.ndarray,
                                   beta: float = 1.0,
                                   df_floor: int = 3) -> np.ndarray:
        w = self.weights(beta=beta, df_floor=df_floor)
        return w[region_clusters]


def pd_factor_calc(image_ids: np.ndarray, clusters: np.ndarray, k: int) -> np.ndarray:
    """Per-cluster count of distinct images (incremental df update), length k."""
    assert image_ids.shape == clusters.shape
    pair = image_ids.astype(np.int64) * (1 << 32) + clusters.astype(np.int64)
    uniq_pair = np.unique(pair)
    cids = (uniq_pair & 0xFFFFFFFF).astype(np.int32)
    counts = np.bincount(cids, minlength=k)
    return counts[:k]

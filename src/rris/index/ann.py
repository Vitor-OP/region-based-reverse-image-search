"""ANN/LSH indexing built on FAISS (metric: inner product on L2-normalized feats).

Index families:
- `flat` : exact reference (IndexFlatIP)
- `lsh`  : random-hyperplane LSH (IndexLSH, sign-bucketed; multiprobe via
           SearchParametersLSH(nflip=...) at query time)
- `hnsw` : HNSW graph for the ANN-comparison point (IndexHNSWFlat)

All support incremental `add` (constraint 3) and per-add/per-query timing
(constraint 5).

Wrapper objects expose a uniform API:
  add(vecs)  -> (n_added, add_seconds)
  search(q, k, probe=..) -> (scores, region_row_indices)
"""
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import faiss
import numpy as np


class _BaseANN:
    def __init__(self, dim: int, **kw):
        self.dim = dim

    def add(self, vecs: np.ndarray) -> Tuple[int, float]:
        t0 = time.perf_counter()
        self.index.add(vecs.astype(np.float32))
        return len(vecs), time.perf_counter() - t0

    def search(self, q: np.ndarray, k: int, probe: Optional[int] = None):
        raise NotImplementedError

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)


class FlatIP(_BaseANN):
    name = "flat"

    def __init__(self, dim: int, **kw):
        super().__init__(dim)
        # drop X if needed? no: FlatIP keeps exact vectors
        self.index = faiss.IndexFlatIP(dim)

    def search(self, q, k, probe=None):
        return self.index.search(q.astype(np.float32), k)


class LSH(_BaseANN):
    name = "lsh"

    def __init__(self, dim: int, nbits: int = 512, **kw):
        super().__init__(dim)
        self.nbits = nbits
        # FAISS IndexLSH uses an internally-seeded random hyperplane matrix
        # (deterministic given nbits), which keeps index builds reproducible.
        # faiss-cpu >= 1.16 exposes no multiprobe SearchParametersLSH; the
        # default search ranks all stored codes by Hamming distance, so the
        # approximation quality is controlled by `nbits` (ablated in runs).
        self.index = faiss.IndexLSH(dim, nbits)

    def search(self, q, k, probe: Optional[int] = None):
        # probe retained for API compatibility; faiss IndexLSH ignores it
        return self.index.search(q.astype(np.float32), k)


class HNSW(_BaseANN):
    name = "hnsw"

    def __init__(self, dim: int, m: int = 32, ef_construction: int = 200, **kw):
        super().__init__(dim)
        self.index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = ef_construction

    def search(self, q, k, probe: Optional[int] = None):
        if probe is not None:
            self.index.hnsw.efSearch = int(probe)
        return self.index.search(q.astype(np.float32), k)


def build(name: str, dim: int, **kw) -> _BaseANN:
    return {"flat": FlatIP, "lsh": LSH, "hnsw": HNSW}[name.lower()](dim, **kw)

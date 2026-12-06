"""Region store: a flat table of regions + an HDF5 feature store.

Layout under data/cache/<tag>/:
- images.csv : image_idx, image_name   (database index order == Dataset order)
- regions.csv: region_id, image_idx, x0, y0, x1, y1, day
- feats.h5  : datasets 'feats' (N x D float16), 'region_ids' (N int64),
              kept sorted by region_id.
"""
import os
from dataclasses import dataclass
from typing import List

import h5py
import numpy as np
import pandas as pd


@dataclass
class RegionStore:
    root: str

    @classmethod
    def create(cls, root: str):
        os.makedirs(root, exist_ok=True)
        return cls(root=root)

    # ---- images ----
    def write_images(self, names: List[str]):
        pd.DataFrame({"image_idx": np.arange(len(names)), "image_name": names}
                     ).to_csv(os.path.join(self.root, "images.csv"), index=False)

    def read_images(self) -> pd.DataFrame:
        return pd.read_csv(os.path.join(self.root, "images.csv"))

    # ---- regions ----
    def write_regions(self, regions: pd.DataFrame):
        regions.to_csv(os.path.join(self.root, "regions.csv"), index=False)

    def read_regions(self) -> pd.DataFrame:
        return pd.read_csv(os.path.join(self.root, "regions.csv"))

    # ---- features ----
    def write_feats(self, region_ids: np.ndarray, feats: np.ndarray):
        order = np.argsort(region_ids)
        with h5py.File(os.path.join(self.root, "feats.h5"), "w") as h5:
            h5.create_dataset("feats", data=feats[order].astype(np.float16))
            h5.create_dataset("region_ids", data=region_ids[order].astype(np.int64))

    def write_query_feats(self, query_names: List[str], feats: np.ndarray):
        with h5py.File(os.path.join(self.root, "query_feats.h5"), "w") as h5:
            h5.create_dataset("query_names", data=np.array(query_names, dtype=h5py.string_dtype()))
            h5.create_dataset("feats", data=feats.astype(np.float16))

    def read_query_feats(self):
        with h5py.File(os.path.join(self.root, "query_feats.h5"), "r") as h5:
            names = [n.decode() if isinstance(n, bytes) else n
                     for n in h5["query_names"][:]]
            return names, h5["feats"][:].astype(np.float32)

    def read_feats(self) -> tuple:
        with h5py.File(os.path.join(self.root, "feats.h5"), "r") as h5:
            n, d = h5["feats"].shape
            out = np.empty((n, d), dtype=np.float32)
            for i in range(0, n, 100_000):  # chunked: avoid fp16+fp32 co-residency
                out[i:i + 100_000] = h5["feats"][i:i + 100_000]
            ids = h5["region_ids"][:]
        return ids, out

    def read_feats_permuted(self, perm: np.ndarray) -> np.ndarray:
        """Float32 features read directly in `perm` row order, chunked.

        Peak RAM = final array + one chunk (no full-copy transient); used by
        the query pipeline to get image-sorted features without doubling the
        feature matrix in memory.
        """
        with h5py.File(os.path.join(self.root, "feats.h5"), "r") as h5:
            n, d = h5["feats"].shape
            assert len(perm) == n
            out = np.empty((n, d), dtype=np.float32)
            C = 100_000
            for i in range(0, n, C):
                sel = np.asarray(perm[i:i + C])
                order = np.argsort(sel)              # h5py needs increasing
                block = h5["feats"][np.sort(sel)]     # (c, d) fp16
                out[i:i + len(sel)] = block[order]    # reorder into perm order
        return out

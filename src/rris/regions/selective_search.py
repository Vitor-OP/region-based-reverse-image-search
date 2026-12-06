"""Region proposal via OpenCV Selective Search, run in parallel across images.

Design decisions (documented in DECISIONS.md):
- SS runs on a resized copy (max side <= `max_side`, default 400) for speed;
  proposal boxes are mapped back to original image coordinates.
- Proposals are filtered by relative area (min_area, max_area), deduplicated
  by pairwise IoU (IoU >= `iou_dedup` removes the later duplicate), and capped
  to `max_proposals` per image (SS returns proposals roughly in decreasing
  quality/size priority, so taking the first N is deterministic).
- The full-image box is always included as a region (whole-image matching
  remains available inside the same region index).
"""
import os
from dataclasses import dataclass
from multiprocessing import Pool
from typing import List, Tuple

import cv2
import numpy as np

cv2.setNumThreads(1)  # parallelism happens across worker processes


@dataclass
class SSConfig:
    max_side: int = 400
    max_proposals: int = 50
    min_area: float = 0.01      # fraction of image area
    max_area: float = 0.95
    iou_dedup: float = 0.7
    min_side_px: int = 16       # absolute minimum box side at proposal scale

    def as_dict(self):
        return dict(vars(self))


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def filter_proposals(boxes: np.ndarray, img_w: int, img_h: int,
                     cfg: SSConfig) -> List[Tuple[int, int, int, int]]:
    area = float(img_w) * img_h
    out: List[Tuple[int, int, int, int]] = []
    for b in boxes:
        x0, y0, w, h = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        x1, y1 = x0 + w, y0 + h
        # clamp to image
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(img_w, x1), min(img_h, y1)
        if x1 - x0 < cfg.min_side_px or y1 - y0 < cfg.min_side_px:
            continue
        rel = ((x1 - x0) * (y1 - y0)) / area
        if rel < cfg.min_area or rel > cfg.max_area:
            continue
        box = (x0, y0, x1, y1)
        if any(_iou(box, kept) >= cfg.iou_dedup for kept in out):
            continue
        out.append(box)
        if len(out) >= cfg.max_proposals:
            break
    return out


def proposals_for_image(path: str, cfg: SSConfig):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    h, w = img.shape[:2]
    scale = cfg.max_side / max(h, w)
    if scale < 1.0:
        small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                          interpolation=cv2.INTER_AREA)
    else:
        small, scale = img, 1.0
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(small)
    ss.switchToSelectiveSearchQuality()
    boxes = ss.process()  # (N, 4) [x, y, w, h] at the small scale, sorted
    inv = 1.0 / scale
    scaled = (boxes.astype(np.float32) * inv).round().astype(np.int32)
    kept = filter_proposals(scaled, w, h, cfg)
    kept.append((0, 0, w, h))  # full image always kept as a region
    return kept


def _worker(args):
    _idx, path, cfg_dict = args
    cfg = SSConfig(**cfg_dict)
    return _idx, proposals_for_image(path, cfg)


def run_selective_search(image_paths: List[str], cfg: SSConfig | None = None,
                          workers: int = 0, chunksize: int = 4):
    """Yield (image_index, [(x0, y0, x1, y1), ...]) for every image.

    Results arrive in completion order; the emitted image_index lets callers
    reassemble deterministically. SS itself is deterministic per image.
    """
    cfg = cfg or SSConfig()
    workers = workers or max(1, (os.cpu_count() or 4) - 1)
    tasks = [(i, p, cfg.as_dict()) for i, p in enumerate(image_paths)]
    with Pool(processes=workers) as pool:
        for idx, rows in pool.imap_unordered(_worker, tasks, chunksize=chunksize):
            yield idx, rows

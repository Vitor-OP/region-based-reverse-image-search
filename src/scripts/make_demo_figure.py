#!/usr/bin/env python3
"""F7: one demo-app interaction as a report figure.

Reproduces the Search tab of demo_app.py headlessly: a selection rectangle
drawn on a database image -> the crop as searched -> top-K results for the
three configurations, with the winning region drawn in red on each hit
(what the demo's galleries show). The source image is excluded from the
results, exactly like the demo does for database-image queries.

Two entry points:

  * CLI (picks the SS box closest to --target-area, or --box if given):
      .venv/bin/python src/scripts/make_demo_figure.py --dataset roxford5k
      .venv/bin/python src/scripts/make_demo_figure.py --box 120 80 400 350

  * make_figure(): called by demo_app.py's "Save F7 figure" button with the
    image and rectangle currently selected in the UI — no store reload, the
    already-loaded engine and a fresh search are reused.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

CONFIGS = [("whole", "whole-image only (ablation)"),
           ("max", "region index, max (baseline)"),
           ("csls", "region index, CSLS (improvement)")]


def pick_selection(boxes: np.ndarray, img_shape, target_rel: float = 0.20):
    """The SS box whose area is closest to `target_rel` of the image."""
    h, w = img_shape[:2]
    rel = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) / float(h * w)
    return boxes[int(np.argmin(np.abs(rel - target_rel)))]


def with_rect(img, box, color="#e41a1c", width=8):
    im = Image.fromarray(np.ascontiguousarray(img)).convert("RGB")
    x0, y0, x1, y1 = [int(v) for v in box]
    ImageDraw.Draw(im).rectangle([x0, y0, x1, y1], outline=color, width=width)
    return im


def make_figure(eng, img, sel, hits, out, topk=4, src_idx=None,
                db_label="", suptitle=None):
    """Render the F7 figure for one interaction and save it to `out`.

    eng      : RegionSearchEngine (loaded store) — only used for metadata
               (region/image counts, lambda, image names, image loading).
    img      : the source image as RGB array (annotator image or db image).
    sel      : selection box (x0, y0, x1, y1) in pixel coords of img.
    hits     : eng.search() output, dict method -> [(idx, score, box)].
    src_idx  : database index of the source image, or None for an external
               (uploaded) query — only used for the caption.
    db_label : e.g. "roxford5k + distractors" for the stats panel.
    """
    plt.rcParams.update({"figure.dpi": 150, "font.size": 8})
    x0, y0, x1, y1 = [int(v) for v in sel]
    crop = np.ascontiguousarray(img[y0:y1, x0:x1])
    src_title = (f"{eng.image_name(src_idx)} (excluded from results)"
                 if src_idx is not None else
                 "uploaded query (external, nothing excluded)")

    n_rows, n_cols = 4, 1 + topk
    fig = plt.figure(figsize=(2.0 * n_cols, 2.2 * n_rows + 1.2))
    gs = fig.add_gridspec(n_rows, n_cols, height_ratios=[2.0, 1, 1, 1],
                          width_ratios=[1.6] + [1] * topk)

    ax = fig.add_subplot(gs[0, 0:2])
    ax.imshow(with_rect(img, sel))
    ax.set_title(f"selection on the source image\n{src_title}", fontsize=8)
    ax.axis("off")
    ax = fig.add_subplot(gs[0, 2:min(4, n_cols)])
    ax.imshow(crop)
    ax.set_title("query region (as searched)", fontsize=8)
    ax.axis("off")
    stats_col = 4 if n_cols >= 5 else min(3, n_cols - 1)
    if stats_col < n_cols:
        ax = fig.add_subplot(gs[0, stats_col])
        ax.axis("off")
        ax.text(0.02, 0.5,
                f"{db_label}"
                + f"\nregions: {eng.pipe.X_sorted.shape[0]}"
                f"\nimages: {eng.ds.db_size()}"
                f"\n$\\lambda$: {eng.lam}, top-{topk}"
                f"\nred box = region that\nwon the aggregation vote",
                va="center", fontsize=6.5, transform=ax.transAxes)

    for r, (method, label) in enumerate(CONFIGS, start=1):
        ax = fig.add_subplot(gs[r, 0])
        ax.axis("off")
        ax.text(0.5, 0.5, label, ha="center", va="center",
                fontsize=8, rotation=90, transform=ax.transAxes)
        for j, (idx, score, box) in enumerate(hits[method][:topk]):
            ax = fig.add_subplot(gs[r, 1 + j])
            im = eng.image(idx)
            if box is not None:
                im = with_rect(im, box)
            ax.imshow(im)
            name = eng.image_name(idx)
            short = name.split("/")[-1][:20]
            ax.set_title(f"#{j + 1} {score:.3f} {short}",
                         fontsize=6,
                         pad=2)
            ax.axis("off")

    fig.suptitle(suptitle or ("Demo app, Search tab: one selection -> the "
                              "crop is searched against the region index"),
                 fontsize=10)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="roxford5k")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--distractors", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--image", default="radcliffe_camera_000139",
                    help="source database image (name or index)")
    ap.add_argument("--target-area", type=float, default=0.20,
                    help="relative selection area to aim for")
    ap.add_argument("--box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                    help="explicit selection box in pixels; overrides "
                         "--target-area")
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--out", default="results/figures/F7_demo_search.png")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(__file__))
    from demo_app import RegionSearchEngine

    eng = RegionSearchEngine(args.dataset, args.data_root,
                             distractors=args.distractors, lam=args.lam)
    if args.image.isdigit():
        src_idx = int(args.image)
    else:
        if args.image not in eng.ds.imlist:
            sys.exit(f"image {args.image!r} not in {args.dataset} imlist")
        src_idx = eng.ds.imlist.index(args.image)

    img = eng.image(src_idx)
    if args.box:
        sel = tuple(args.box)
    else:
        boxes = eng.boxes_of_image(src_idx)
        sel = pick_selection(boxes, img.shape, args.target_area)

    q = eng.describe(np.ascontiguousarray(
        img[int(sel[1]):int(sel[3]), int(sel[0]):int(sel[2])]))
    hits = eng.search(q, exclude_idx=src_idx)

    db_label = args.dataset + (" + distractors" if args.distractors else "")
    out = make_figure(eng, img, sel, hits, args.out, topk=args.topk,
                      src_idx=src_idx, db_label=db_label)
    print("saved", out)


if __name__ == "__main__":
    main()

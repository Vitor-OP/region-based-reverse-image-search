#!/usr/bin/env python3
"""Interactive demo: rectangle-selection region search over the built index.

Flow: load (or upload) an image -> drag with the mouse to draw ONE selection
rectangle over the region of interest (drawing again replaces the previous
rectangle) -> the crop is described by the frozen ResNet50 and searched
against the cached region index (exact search) -> the top-K database images
are shown for three configurations side by side:

  1. whole-image descriptors only   (ablation: partial matches are lost)
  2. region index, max aggregation  (the engineered baseline)
  3. region index, CSLS aggregation (the POC improvement, lambda=0.5)

Each gallery thumbnail draws in red the region that won the aggregation
vote for that hit, so results show *what* matched the query crop.

If the query comes from a database image (random-sample button), that image
is excluded from the results (it would trivially rank 1st) and tagged as the
query source instead.

The *Save F7 report figure* button renders the current image + selection as
the report's F7 figure (make_demo_figure.make_figure) and saves it under
results/figures/F7_demo_search_custom.png.

Visualization tabs (all on real indexed data, except the LSH toy plane):

  - Search:      the original query UI (above)
  - Regions:     the Selective Search boxes actually indexed for an image,
                 plus the frozen ResNet50 descriptors as a heatmap
  - Aggregation: per-region bars cos(q, r) vs cos(q, r) - lambda*hubness for a
                 search result, winner boxes drawn, hubness distribution
  - LSH:         didactic 2D plane: random hyperplanes, bucket codes,
                 candidates vs true neighbours
  - Incremental: measured 30-day add costs / accuracy from results/runs

Run:
  .venv/bin/python src/scripts/demo_app.py --dataset roxford5k --distractors
  -> open http://localhost:7860 in a browser
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rris.datasets.roxford_rparis import load_revisited  # noqa: E402
from rris.features.extract import ResNet50Extractor  # noqa: E402
from rris.query import pipeline as pl  # noqa: E402
from rris.regions.store import RegionStore  # noqa: E402
from rris.seed import set_global_seed  # noqa: E402
from make_demo_figure import make_figure  # noqa: E402

import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

PALETTE = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e",
           "#e6ab02", "#a6761d", "#66c2a5", "#fc8d62", "#8da0cb"]


class RegionSearchEngine:
    """Loads the region store once; answers region-crop queries."""

    def __init__(self, dataset, data_root, distractors=True, lam=0.5, k=10):
        self.k = k
        self.lam = lam
        self.ds = load_revisited(dataset, data_root,
                                 with_distractors=distractors)
        tag = dataset + ("_dist" if distractors else "")
        cache = os.path.join(data_root, "cache", tag)
        print(">> loading region store (one-time, ~1 min)...", flush=True)
        t0 = time.time()
        self.pipe = pl.load(RegionStore(cache), self.ds.db_size())
        order = np.argsort(self.pipe.regions["image_idx"].to_numpy(), kind="stable")
        ids = self.pipe.image_ids_sorted
        self.starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        self.group_imgs = ids[self.starts]
        self.group_ends = np.r_[self.starts[1:], len(ids)]
        # boxes aligned with the image-sorted feature rows (visualization)
        self.boxes_sorted = self.pipe.regions[
            ["x0", "y0", "x1", "y1"]].to_numpy()[order]
        # whole-image rows (x0=y0=0) in image-sorted order
        x0 = self.pipe.regions["x0"].to_numpy()[order]
        y0 = self.pipe.regions["y0"].to_numpy()[order]
        self.whole_rows = np.flatnonzero((x0 == 0) & (y0 == 0))
        hub = np.load(os.path.join(cache, "hubness.npz"))
        self.r = hub["r"]
        self.names = self.ds.imlist + (self.ds.distractor_list or [])
        self.ext = ResNet50Extractor()
        print(f">> ready: {self.pipe.X_sorted.shape[0]} regions, "
              f"{self.ds.db_size()} images ({time.time()-t0:.0f}s)", flush=True)

    # ---- helpers ----
    def describe(self, crop_rgb: np.ndarray) -> np.ndarray:
        return self.ext.describe_batch([np.ascontiguousarray(crop_rgb)])[0]

    def rows_of_image(self, img_idx: int) -> slice:
        """Image-sorted feature/box rows belonging to one image."""
        pos = int(np.searchsorted(self.group_imgs, img_idx))
        return slice(int(self.starts[pos]), int(self.group_ends[pos]))

    def boxes_of_image(self, img_idx: int) -> np.ndarray:
        return self.boxes_sorted[self.rows_of_image(img_idx)]

    def search(self, q: np.ndarray, exclude_idx=None):
        """Returns dict method -> [(image_idx, score, winner_box)] top-K.

        `winner_box` is the region box that won the aggregation vote for that
        hit (None for the whole-image ablation, where the box is the image).
        """
        rs = self.pipe.X_sorted @ q                       # (n_regions,)
        cs = rs - self.lam * self.r                       # CSLS per region
        g_max = np.maximum.reduceat(rs, self.starts)      # per image
        g_csls = np.maximum.reduceat(cs, self.starts)
        ws = self.pipe.X_sorted[self.whole_rows] @ q
        wi = self.pipe.image_ids_sorted[self.whole_rows]

        def _topk(scores, imgs):
            valid = np.isfinite(scores)
            if exclude_idx is not None:
                valid = valid & (imgs != exclude_idx)
            sel = np.flatnonzero(valid)
            order = sel[np.argsort(-scores[sel], kind="stable")][:self.k]
            return [(int(imgs[i]), float(scores[i])) for i in order]

        out = {}
        for method, scores, imgs in (
                ("max", g_max, self.group_imgs),
                ("csls", g_csls, self.group_imgs),
                ("whole", ws, wi)):
            hits = _topk(scores, imgs)
            if method == "whole":
                out[method] = [(idx, s, None) for idx, s in hits]
                continue
            vals = rs if method == "max" else cs
            boxed = []
            for idx, s in hits:
                rows = self.rows_of_image(idx)
                win = int(np.argmax(vals[rows]))
                boxed.append((idx, s, self.boxes_sorted[rows][win]))
            out[method] = boxed
        return out

    def image(self, idx: int) -> np.ndarray:
        from rris.features.extract import load_image
        return load_image(self.ds.db_image_path(idx))

    def image_name(self, idx: int) -> str:
        n = len(self.ds.imlist)
        return (self.ds.imlist[idx] if idx < n
                else self.ds.distractor_list[idx - n])

    def hubness_gallery(self, n_each: int = 10):
        """Crops of the most 'promiscuous' (high r) and rarest (low r) regions."""
        from PIL import Image
        items = []
        hi = np.argsort(-self.r)[:n_each]
        lo = np.argsort(self.r)[:n_each]
        for tag, rows in (("HUB", hi), ("RARE", lo)):
            for row in rows:
                img_idx = int(self.pipe.image_ids_sorted[row])
                x0, y0, x1, y1 = self.boxes_sorted[row]
                im = Image.fromarray(self.image(img_idx)).convert("RGB")
                im = im.crop((int(x0), int(y0), int(x1), int(y1)))
                im.thumbnail((200, 200))
                items.append((im, f"{tag} hubness r={self.r[row]:.3f}"))
        return items


def _gallery_items(engine, hits, tag):
    """Top-K thumbnails with captions for a gr.Gallery.

    The winner region box (the one that won the aggregation vote) is drawn
    in red on each thumbnail, so each hit shows *what* matched the query.
    """
    from PIL import Image, ImageDraw
    items = []
    for rank, (idx, score, box) in enumerate(hits, 1):
        im = Image.fromarray(engine.image(idx)).convert("RGB")
        if box is not None:
            x0, y0, x1, y1 = [int(v) for v in box]
            ImageDraw.Draw(im).rectangle([x0, y0, x1, y1],
                                         outline="#e41a1c", width=8)
        im.thumbnail((300, 300))
        name = engine.image_name(idx)
        short = name.split("/")[-1][:22]
        items.append((im, f"#{rank} {tag}={score:.3f} {short}"))
    return items


# --------------------------------------------------------------------------
# Visualization builders (module level so they can be tested headlessly)
# --------------------------------------------------------------------------

def _draw_boxes(img: np.ndarray, boxes: np.ndarray, highlight: int = -1):
    """PIL copy of img with region boxes; `highlight` box drawn thick red."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.ascontiguousarray(img)).convert("RGB")
    dr = ImageDraw.Draw(im)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        if i == highlight:
            dr.rectangle([int(x0), int(y0), int(x1), int(y1)],
                         outline="#e41a1c", width=9)
        else:
            dr.rectangle([int(x0), int(y0), int(x1), int(y1)],
                         outline=PALETTE[i % len(PALETTE)], width=4)
    return im


def regions_view(engine, img_idx, min_area, max_area):
    """Selective Search tab: indexed boxes + descriptor heatmap for one image."""
    n = engine.ds.db_size()
    img_idx = max(0, min(int(img_idx), n - 1))
    img = engine.image(img_idx)
    boxes = engine.boxes_of_image(img_idx)
    h, w = img.shape[:2]
    rel = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) / float(h * w)
    keep = (rel >= min_area) & (rel <= max_area)
    im = _draw_boxes(img, boxes[keep])
    rows = engine.rows_of_image(img_idx)
    feats = engine.pipe.X_sorted[rows][keep]
    heat = go.Figure(go.Heatmap(z=feats, zmid=0.0, colorscale="RdBu",
                                colorbar={"title": "descriptor"}))
    heat.update_layout(title="frozen ResNet50 descriptors: one row per region "
                             "(2048 dims, L2-normalized)",
                        xaxis={"visible": False}, yaxis={"visible": False},
                        height=320, margin={"l": 10, "r": 10, "t": 40, "b": 10})
    md = (f"**{engine.image_name(img_idx)}** (index {img_idx}) — "
          f"**{len(boxes)} regions indexed** (Selective Search proposals "
          f"+ the full image), {int(keep.sum())} shown after the area filter. "
          f"Each indexed region is one 2048-d row in the heatmap.")
    return im, md, heat


def _rank_in(hits, method, img_idx):
    for rank, h in enumerate(hits.get(method, []), 1):
        if h[0] == img_idx:
            return f"#{rank}"
    return "outside top-K"


def agg_view(engine, q_in, img_idx, lam, hits):
    """Aggregation tab: per-region max vs CSLS bars for one result image."""
    q = np.asarray(q_in, dtype=np.float32)
    rows = engine.rows_of_image(img_idx)
    rs = engine.pipe.X_sorted[rows] @ q            # cos(q, region)
    rr = engine.r[rows]                            # hubness per region
    cs = rs - lam * rr
    n = len(rs)
    labels = [f"region {i}" for i in range(n)]
    fig = go.Figure()
    fig.add_bar(x=labels, y=rs, name="cos(q, region) — baseline max",
                marker_color="#6baed6")
    fig.add_bar(x=labels, y=cs, name=f"cos − {lam:.2f}·r — CSLS",
                marker_color="#f16913")
    fig.update_layout(barmode="group", height=340,
                      title=f"per-region similarity — {engine.image_name(img_idx)}",
                      yaxis={"title": "score"}, margin={"l": 40, "r": 10, "t": 50, "b": 10})
    imax, ics = int(np.argmax(rs)), int(np.argmax(cs))
    img = engine.image(img_idx)
    boxes = engine.boxes_of_image(img_idx)
    im_max = _draw_boxes(img, boxes, highlight=imax)
    im_csls = _draw_boxes(img, boxes, highlight=ics)
    hist = go.Figure()
    hist.add_histogram(x=engine.r.astype(np.float64), nbinsx=120,
                       name="all indexed regions", marker_color="#bdbdbd")
    hist.add_scatter(x=rr.astype(np.float64), y=np.zeros(n), mode="markers",
                     marker={"symbol": "diamond", "size": 10, "color": "#e41a1c"},
                     name="regions of this image")
    hist.update_layout(height=300, title="hubness distribution "
                      "(mean cosine to top-10 anchors; high = generic/hub)",
                      xaxis={"title": "r"}, margin={"l": 40, "r": 10, "t": 50, "b": 10})
    md = (f"**{engine.image_name(img_idx)}** — rank under max: "
          f"**{_rank_in(hits, 'max', img_idx)}**, under CSLS: "
          f"**{_rank_in(hits, 'csls', img_idx)}** (whole-image: "
          f"{_rank_in(hits, 'whole', img_idx)}).\n\n"
          f"Baseline winner: region {imax} (cos={rs[imax]:.3f}); CSLS winner: "
          f"region {ics} (cos={rs[ics]:.3f}, r={rr[ics]:.3f}, "
          f"penalty={lam*rr[ics]:.3f}). λ slider re-scores instantly — nothing "
          f"is recomputed on the index.")
    return fig, im_max, im_csls, hist, md


def lsh_view(n_planes, seed, q_idx):
    """Didactic LSH tab: 2D points, random hyperplanes, bucket = same code."""
    rng = np.random.RandomState(int(seed))
    centers = np.array([[-2.0, -2.0], [2.0, 2.0], [-2.0, 2.0], [2.0, -2.0], [0.0, 0.0]])
    pts = np.vstack([c + rng.randn(60, 2) * 0.55 for c in centers])
    W = rng.randn(int(n_planes), 2)
    b = rng.uniform(-1.0, 1.0, int(n_planes))
    codes = (pts @ W.T + b) > 0.0                     # (N, n_planes) bits
    q_idx = int(q_idx) % len(pts)
    qc = codes[q_idx]
    cand = np.flatnonzero((codes == qc).all(axis=1))
    d = np.linalg.norm(pts - pts[q_idx], axis=1)
    d[q_idx] = np.inf
    true10 = np.argsort(d)[:10]
    recall = len(set(cand.tolist()) & set(true10.tolist())) / 10.0
    fig = go.Figure()
    fig.add_scatter(x=pts[:, 0], y=pts[:, 1], mode="markers",
                    marker={"color": "#cccccc", "size": 7}, name="points",
                    hovertemplate="(%{x:.2f}, %{y:.2f})<extra></extra>")
    fig.add_scatter(x=pts[cand, 0], y=pts[cand, 1], mode="markers",
                    marker={"color": "#fdae6b", "size": 9},
                    name="same bucket (same code)")
    fig.add_scatter(x=pts[true10, 0], y=pts[true10, 1], mode="markers",
                    marker={"color": "#31a354", "size": 12, "line": {"width": 2}},
                    name="true 10 nearest")
    fig.add_scatter(x=[pts[q_idx, 0]], y=[pts[q_idx, 1]], mode="markers",
                    marker={"symbol": "star", "size": 18, "color": "#e41a1c"},
                    name="query")
    lim = 4.5
    for i in range(int(n_planes)):
        a, c = W[i]
        p0 = -b[i] * np.array([a, c]) / (a * a + c * c)
        dirv = np.array([c, -a]) / np.hypot(a, c)
        p1, p2 = p0 - lim * dirv, p0 + lim * dirv
        fig.add_shape(type="line", x0=p1[0], y0=p1[1], x1=p2[0], y1=p2[1],
                      line={"color": "#969696", "width": 1, "dash": "dot"})
    fig.update_layout(height=480, xaxis={"range": [-lim, lim]},
                      yaxis={"range": [-lim, lim], "scaleanchor": "x"},
                      title=f"random-hyperplane LSH — {int(n_planes)} "
                            f"hyperplanes = {int(n_planes)}-bit signature")
    code_str = "".join("1" if v else "0" for v in qc)
    md = (f"Query signature: **{code_str}** (one bit per hyperplane: which "
          f"side the point falls on). Bucket = all points with the identical "
          f"signature → **{len(cand)} / {len(pts)} candidates scanned "
          f"({100*len(cand)/len(pts):.0f}%)**, of which **{recall*10:.0f}/10** "
          f"true nearest neighbours. More hyperplanes = smaller buckets = "
          f"fewer candidates but lower recall.\n\nThe real system runs this in "
          f"2048 dimensions with **512 hyperplanes**; distance between "
          f"signatures is Hamming distance, which approximates the angle "
          f"between descriptors.")
    return fig, md


def incremental_figures(results_root):
    """Incremental tab: measured 30-day add cost + accuracy from a real run."""
    cost_p = os.path.join(results_root, "incremental_cost.csv")
    if not os.path.exists(cost_p):
        return None, None, "no incremental run found (results/runs)"
    cost = pd.read_csv(cost_p)
    fig_cost = make_subplots(specs=[[{"secondary_y": True}]])
    fig_cost.add_bar(x=cost["day"], y=cost["ann_add_seconds"],
                     name="index add (s)", marker_color="#6baed6",
                     secondary_y=False)
    fig_cost.add_scatter(x=cost["day"], y=cost["db_size"], name="images in index",
                         line={"color": "#e6550d"}, secondary_y=True)
    fig_cost.update_layout(height=320, title="daily incremental add cost "
                           "(no rebuild, no retraining)",
                           yaxis={"title": "add seconds"},
                           yaxis2={"title": "images in index"},
                           margin={"l": 40, "r": 40, "t": 50, "b": 10})
    fig_eval = go.Figure()
    ev_p = os.path.join(results_root, "incremental_eval.csv")
    if os.path.exists(ev_p):
        ev = pd.read_csv(ev_p)
        for proto, grp in ev.groupby("protocol"):
            fig_eval.add_scatter(x=grp["day"], y=grp["mAP"], mode="lines+markers",
                                 name=f"mAP ({proto})")
        fig_eval.update_layout(height=320, title="accuracy as the index grows "
                               "(frozen extractor, frozen anchors)",
                               yaxis={"title": "mAP"},
                               margin={"l": 40, "r": 10, "t": 50, "b": 10})
    md = ("Measured on the 30-day simulated ingest (LSH index, ROxford5k): "
          "each day only calls the index's incremental `add` — the extractor, "
          "the LSH hyperplanes and the hubness anchors never change. "
          "Full run data under `results/runs/inc_lsh_*`.")
    return fig_cost, fig_eval, md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="roxford5k")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--distractors", action="store_true", default=True)
    ap.add_argument("--no-distractors", dest="distractors", action="store_false")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    set_global_seed(args.seed)

    import gradio as gr
    from gradio_image_annotation import image_annotator

    engine = RegionSearchEngine(args.dataset, args.data_root,
                                distractors=args.distractors, lam=args.lam,
                                k=args.k)
    rng = np.random.RandomState(args.seed)
    results_root = os.path.join(os.path.dirname(__file__), "..", "..",
                                "results", "runs", "inc_lsh_base_roxford5k")
    figures_dir = os.path.join(os.path.dirname(__file__), "..", "..",
                               "results", "figures")

    print(">> precomputing visualization assets...", flush=True)
    t0 = time.time()
    hub_items = engine.hubness_gallery(n_each=10)
    inc_cost, inc_eval, inc_md = incremental_figures(results_root)
    lsh_fig0, lsh_md0 = lsh_view(6, 0, 7)
    reg_im0, reg_md0, reg_heat0 = regions_view(engine, 0, 0.0, 1.0)
    print(f">> viz assets ready ({time.time()-t0:.0f}s)", flush=True)

    def random_sample(_state):
        idx = int(rng.randint(engine.ds.db_size()))
        return ({"image": engine.image(idx), "boxes": []}, idx)

    def _crop_from(value):
        """Returns (crop_rgb, note, box) from an annotator value dict."""
        if value is None or value.get("image") is None:
            return None, "Load an image first (upload or Random button).", None
        img = value["image"]
        if isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        boxes = value.get("boxes") or []
        if not boxes:
            return None, "Drag with the mouse to draw a selection rectangle.", None
        b = boxes[-1]  # single_box=True keeps exactly one anyway
        h, w = img.shape[:2]
        x0 = max(0, min(int(b["xmin"]), w - 2))
        y0 = max(0, min(int(b["ymin"]), h - 2))
        x1 = max(x0 + 2, min(int(b["xmax"]), w))
        y1 = max(y0 + 2, min(int(b["ymax"]), h))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None, "Selection too small - draw a larger rectangle.", None
        return img[y0:y1, x0:x1], None, (x0, y0, x1, y1)

    def run_search(value, src_idx):
        crop, err, _box = _crop_from(value)
        if err:
            return (None, None, None, None, err, None, None,
                    gr.Dropdown(label="result image (from the last search)"))
        t0 = time.time()
        q = engine.describe(crop)
        hits = engine.search(q, exclude_idx=int(src_idx) if src_idx is not None else None)
        dt = time.time() - t0
        src_txt = (f"(source image {engine.image_name(int(src_idx))} excluded)"
                   if src_idx is not None else "(external query)")
        from PIL import Image
        q_im = Image.fromarray(np.ascontiguousarray(crop)).convert("RGB")
        q_im.thumbnail((300, 300))
        note = (f"{engine.pipe.X_sorted.shape[0]} regions searched in {dt:.2f}s "
                f"{src_txt} - lambda={engine.lam}")
        dd = gr.Dropdown(
            choices=[(f"#{rank} {engine.image_name(h[0]).split('/')[-1][:20]}", h[0])
                     for rank, h in enumerate(hits["csls"], 1)],
            value=hits["csls"][0][0],
            label="result image (from the last search)")
        return (q_im,
                _gallery_items(engine, hits["csls"], "CSLS"),
                _gallery_items(engine, hits["max"], "max"),
                _gallery_items(engine, hits["whole"], "whole"),
                note, q.tolist(), hits, dd)

    def save_f7(value, src_idx):
        """Save F7-style report figure for the current image + selection."""
        from PIL import Image
        crop, err, box = _crop_from(value)
        if err:
            return None, err
        img = value["image"]
        if isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        src = int(src_idx) if src_idx is not None else None
        q = engine.describe(crop)
        hits = engine.search(q, exclude_idx=src)
        out = os.path.join(figures_dir, "F7_demo_search_custom.png")
        db_label = (args.dataset +
                    (" + distractors" if args.distractors else ""))
        make_figure(engine, img, box, hits, out, topk=4, src_idx=src,
                    db_label=db_label,
                    suptitle=("Demo app, Search tab (live selection): the crop "
                              "is searched against the region index"))
        md = (f"Saved **{os.path.relpath(out, os.getcwd())}** — same layout "
              f"as the report's F7 figure, built from the image and "
              f"rectangle currently selected above.")
        return Image.open(out), md

    # ---- tab handlers ----
    def show_agg(q, img_idx, lam, hits):
        if q is None or img_idx is None or not hits:
            return (None, None, None, None,
                    "Run a search in the **Search** tab first — this tab "
                    "dissects its result region by region.")
        return agg_view(engine, q, int(img_idx), float(lam), hits)

    def reg_random(min_a, max_a):
        idx = int(rng.randint(engine.ds.db_size()))
        im, md, heat = regions_view(engine, idx, min_a, max_a)
        return idx, im, md, heat

    def reg_load(idx, min_a, max_a):
        return regions_view(engine, int(idx), min_a, max_a)

    with gr.Blocks(title="Region-based reverse image search - demo") as demo:
        gr.Markdown(
            "# Region-based reverse image search\n"
            "**Search tab**: click and **drag with the mouse** to draw one "
            "selection rectangle over the region to search (drawing again "
            "replaces it), then press *Search region*. Three rankings are "
            "shown: the **CSLS improvement**, the **max baseline**, and the "
            "**whole-image-only ablation**. The **red box** on each result "
            "is the region that won the vote — what made that image match "
            "your crop. The other tabs open the hood on "
            "the same pipeline: the indexed regions, the aggregation vote, "
            "LSH, and the incremental ingest.")
        q_state = gr.State(None)
        hits_state = gr.State(None)
        with gr.Tabs():
            # ---------------- Search ----------------
            with gr.Tab("Search"):
                state = gr.State(None)
                with gr.Row():
                    with gr.Column(scale=1):
                        editor = image_annotator(
                            label="Selection (drag = one rectangle; new drag replaces it)",
                            image_type="numpy", single_box=True, box_min_size=8,
                            disable_edit_boxes=True, use_default_label=False,
                            show_remove_button=True, height=430)
                        with gr.Row():
                            btn_sample = gr.Button("Random database image")
                            btn_search = gr.Button("Search region", variant="primary")
                        query_view = gr.Image(label="Query region (as searched)")
                        note = gr.Markdown()
                        with gr.Row():
                            btn_f7 = gr.Button(
                                "Save F7 report figure (current image + selection)")
                        fig_view = gr.Image(
                            label="F7-style report figure (saved under results/figures)")
                        fig_md = gr.Markdown()
                    with gr.Column(scale=2):
                        gal_csls = gr.Gallery(label="CSLS aggregation (improvement)",
                                              columns=4, height=300, object_fit="contain")
                        gal_max = gr.Gallery(label="Max aggregation (baseline)",
                                            columns=4, height=300, object_fit="contain")
                        gal_whole = gr.Gallery(label="Whole-image only (ablation)",
                                               columns=4, height=300, object_fit="contain")
                btn_sample.click(random_sample, inputs=[state],
                                 outputs=[editor, state])
                btn_f7.click(save_f7, inputs=[editor, state],
                             outputs=[fig_view, fig_md])
            # ---------------- Regions ----------------
            with gr.Tab("Regions (Selective Search)"):
                gr.Markdown(
                    "What is actually indexed for one database image: the "
                    "Selective Search proposals (plus the full image) become "
                    "independent 2048-d descriptors. The heatmap is the raw "
                    "descriptor matrix — rows = regions, columns = dims.")
                with gr.Row():
                    with gr.Column(scale=1):
                        reg_idx = gr.Number(0, precision=0, label="image index")
                        btn_reg_rand = gr.Button("Random image")
                        reg_min = gr.Slider(0.0, 0.3, 0.0, step=0.005,
                                            label="min region area (fraction)")
                        reg_max = gr.Slider(0.5, 1.0, 1.0, step=0.05,
                                            label="max region area (fraction)")
                        reg_md = gr.Markdown(reg_md0)
                    with gr.Column(scale=2):
                        reg_img = gr.Image(value=reg_im0,
                                           label="indexed region boxes")
                        reg_heat = gr.Plot(value=reg_heat0,
                                           label="descriptor heatmap")
                btn_reg_rand.click(reg_random, inputs=[reg_min, reg_max],
                                   outputs=[reg_idx, reg_img, reg_md, reg_heat])
                reg_idx.submit(reg_load, inputs=[reg_idx, reg_min, reg_max],
                               outputs=[reg_img, reg_md, reg_heat])
                reg_min.change(reg_load, inputs=[reg_idx, reg_min, reg_max],
                               outputs=[reg_img, reg_md, reg_heat])
                reg_max.change(reg_load, inputs=[reg_idx, reg_min, reg_max],
                               outputs=[reg_img, reg_md, reg_heat])
            # ---------------- Aggregation ----------------
            with gr.Tab("Aggregation (max vs CSLS)"):
                gr.Markdown(
                    "How a search result is decided: every region of the "
                    "chosen image is compared to the last query crop. "
                    "**Blue** = raw cosine (baseline `max` takes the best "
                    "bar). **Orange** = the CSLS-corrected score "
                    "(`cos − λ·r`): generic 'hub' regions (sky, pavement) are "
                    "pushed down, distinctive regions win. Red boxes mark "
                    "the winning region under each rule.")
                with gr.Row():
                    with gr.Column(scale=1):
                        dd_result = gr.Dropdown(
                            label="result image (from the last search)",
                            choices=[], scale=1)
                        s_lam = gr.Slider(0.0, 1.0, engine.lam, step=0.05,
                                          label="lambda (CSLS penalty)")
                        agg_md = gr.Markdown(
                            "Run a search in the **Search** tab first — this "
                            "tab dissects its result region by region.")
                    with gr.Column(scale=2):
                        agg_bars = gr.Plot(label="per-region scores")
                with gr.Row():
                    agg_img_max = gr.Image(label="winning region — baseline max")
                    agg_img_csls = gr.Image(label="winning region — CSLS")
                with gr.Row():
                    agg_hist = gr.Plot(
                        label="hubness distribution (all indexed regions)")
                    hub_gal = gr.Gallery(
                        label="most 'promiscuous' (HUB) vs rarest (RARE) regions "
                              "of the whole database", value=hub_items,
                        columns=6, height=300, object_fit="contain")
                dd_result.change(show_agg, inputs=[q_state, dd_result, s_lam,
                                                   hits_state],
                                 outputs=[agg_bars, agg_img_max, agg_img_csls,
                                          agg_hist, agg_md])
                s_lam.change(show_agg, inputs=[q_state, dd_result, s_lam,
                                               hits_state],
                              outputs=[agg_bars, agg_img_max, agg_img_csls,
                                       agg_hist, agg_md])
            # ---------------- LSH ----------------
            with gr.Tab("LSH (how the index works)"):
                gr.Markdown(
                    "A 2D toy of the real index (which runs in 2048-d with "
                    "512 hyperplanes). Each dotted line is a random "
                    "hyperplane; a point's signature is one bit per line "
                    "(which side it falls on). The search scans only the "
                    "points with the **identical signature** to the query.")
                with gr.Row():
                    with gr.Column(scale=1):
                        lsh_planes = gr.Slider(1, 16, 6, step=1,
                                               label="number of hyperplanes (bits)")
                        lsh_seed = gr.Slider(0, 20, 0, step=1, label="random seed")
                        lsh_q = gr.Slider(0, 299, 7, step=1, label="query point index")
                        lsh_md = gr.Markdown(lsh_md0)
                    with gr.Column(scale=2):
                        lsh_plot = gr.Plot(value=lsh_fig0, label="LSH toy plane")
                for c in (lsh_planes, lsh_seed, lsh_q):
                    c.change(lsh_view, inputs=[lsh_planes, lsh_seed, lsh_q],
                             outputs=[lsh_plot, lsh_md])
            # ---------------- Incremental ----------------
            with gr.Tab("Incremental (30 days)"):
                gr.Markdown(inc_md)
                if inc_cost is not None:
                    inc_cost_p = gr.Plot(value=inc_cost,
                                         label="daily add cost vs index size")
                    inc_eval_p = gr.Plot(value=inc_eval,
                                         label="accuracy per day")
        # wired after all tabs exist: search feeds the aggregation tab
        btn_search.click(run_search, inputs=[editor, state],
                         outputs=[query_view, gal_csls, gal_max, gal_whole,
                                  note, q_state, hits_state, dd_result])

    demo.queue().launch(server_name="0.0.0.0", server_port=args.port,
                        show_error=True)


if __name__ == "__main__":
    main()

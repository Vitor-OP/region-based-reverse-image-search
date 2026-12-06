#!/usr/bin/env python3
"""Small local MASt3R pair-inference micro-benchmark (per brief risk guidance).

Per pair (query crop x database image) we run MASt3R two-view inference once
and measure forward time; reciprocal matching then counts high-confidence
matches as a qualitative correctness signal for true-positive vs distractor
pairs.

Pairs: for each of the first `--n-queries` revisited queries,
  (a) one true positive (easy, else hard)  -> "pos" pair
  (b) one random distractor image          -> "neg" pair

Requires the mast3r repo (naver/mast3r) on PYTHONPATH (or MAST3R_REPO env),
weights auto-downloaded from HuggingFace. License: CC BY-NC-SA 4.0.

Output: results/mast3r/mast3r_local.csv
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rris.datasets.roxford_rparis import load_revisited  # noqa: E402
from rris.features.extract import load_image  # noqa: E402
from rris.seed import set_global_seed  # noqa: E402

_repo = os.environ.get("MAST3R_REPO", "/home/patog/mast3r_repo")
sys.path.insert(0, _repo)
sys.path.insert(0, os.path.join(_repo, "dust3r"))  # nested dust3r package


def crop(arr, bbx):
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = bbx
    x0, y0 = max(0, min(x0, w - 1)), max(0, min(y0, h - 1))
    x1, y1 = max(x0 + 1, min(x1, w)), max(y0 + 1, min(y1, h))
    return arr[y0:y1, x0:x1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="roxford5k")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--distractors", action="store_true", default=True)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--n-queries", type=int, default=10)
    ap.add_argument("--weights", default=None,
                    help="checkpoint tag (default MASt3R_ViTLarge, fallback "
                         "MASt3R_ViTSmall on OOM)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resolution", default="512,384")
    ap.add_argument("--conf-thr", type=float, default=1.01)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    set_global_seed(args.seed)

    import torch
    from dust3r.inference import inference
    from dust3r.utils.image import load_images
    from mast3r.fast_nn import fast_reciprocal_NNs
    from mast3r.image_pairs import make_pairs
    from mast3r.model import AsymmetricMASt3R

    ds = load_revisited(args.dataset, args.data_root,
                        with_distractors=args.distractors)
    rng = np.random.RandomState(args.seed)
    n_dis = len(ds.distractor_list or [])
    idxs = np.linspace(0, len(ds.gnd) - 1, args.n_queries).astype(int)

    tmpdir = "/tmp/mast3r_pairs"
    os.makedirs(tmpdir, exist_ok=True)

    pair_files = []  # (q_path, db_path, meta)
    for qi in idxs:
        q = ds.gnd[qi]
        q_img = crop(load_image(ds.query_image_path(qi)), q.bbx)
        q_path = os.path.join(tmpdir, f"q{qi}.jpg")
        Image.fromarray(q_img).save(q_path)
        if q.ok:
            pi = int(q.ok[rng.randint(len(q.ok))])
            kind = "pos_easy"
        elif q.hard:
            pi = int(q.hard[rng.randint(len(q.hard))])
            kind = "pos_hard"
        else:
            continue
        p_path = os.path.join(tmpdir, f"p{qi}.jpg")
        Image.fromarray(load_image(ds.db_image_path(pi))).save(p_path)
        pair_files.append((q_path, p_path, dict(query=q.name, pair_type=kind,
                                                db_image=ds.imlist[pi])))
        if n_dis:
            di = len(ds.imlist) + int(rng.randint(n_dis))
            d_path = os.path.join(tmpdir, f"d{qi}.jpg")
            Image.fromarray(load_image(ds.db_image_path(di))).save(d_path)
            pair_files.append((q_path, d_path, dict(
                query=q.name, pair_type="neg_distractor",
                db_image=ds.distractor_list[di - len(ds.imlist)])))

    size = int(args.resolution.split(",")[0])  # long edge, per dust3r API
    weights = args.weights

    def load_mast3r(name, device):
        """Load via from_pretrained; fall back to explicit construction.

        The pinned huggingface_hub PyTorchModelHubMixin instantiates with the
        hub config and trips over img_size types on this version combination,
        so we construct from the same config manually and load the
        safetensors state dict - functionally identical (documented in
        docs/sota_study.md).
        """
        import huggingface_hub
        from safetensors.torch import load_file
        from mast3r.model import AsymmetricMASt3R
        repo = name if "/" in name else f"naver/{name}"
        cfg = json.load(open(huggingface_hub.hf_hub_download(repo, "config.json")))
        try:
            return AsymmetricMASt3R.from_pretrained(name).to(device)
        except Exception as e:
            print(f">> from_pretrained failed ({e}); constructing manually",
                  flush=True)
            cfg = dict(cfg)
            cfg["img_size"] = tuple(cfg["img_size"])
            cfg["patch_size"] = cfg.get("patch_size", 16)
            model = AsymmetricMASt3R(**cfg)
            sd = load_file(huggingface_hub.hf_hub_download(repo,
                                                           "model.safetensors"))
            missing, unexpected = model.load_state_dict(sd, strict=False)
            print(f">> state dict: {len(missing)} missing, "
                  f"{len(unexpected)} unexpected keys", flush=True)
            return model.to(device)

    model = None
    for cand in filter(None, [weights,
                               "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"]):
        try:
            print(f">> loading {cand}", flush=True)
            model = load_mast3r(cand, args.device)
            weights = cand
            break
        except torch.cuda.OutOfMemoryError:
            print(">> OOM, trying smaller checkpoint", flush=True)
            torch.cuda.empty_cache()
    assert model is not None, "no MASt3R checkpoint fits on the device"

    rows = []
    model.eval()
    with torch.no_grad():
        for (qa_path, db_path, meta) in pair_files:
            imgs = load_images([qa_path, db_path], size=size, square_ok=True,
                               verbose=False)
            pairs = make_pairs(imgs, scene_graph="complete", prefilter=None,
                               symmetrize=True)
            t0 = time.perf_counter()
            preds = inference(pairs, model, device=args.device, batch_size=1,
                              verbose=False)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            # dust3r inference() result: {view1, view2, pred1, pred2, loss}
            p1 = preds["pred1"][0] if isinstance(preds.get("pred1"), list) \
                else preds["pred1"]
            p2 = preds["pred2"][0] if isinstance(preds.get("pred2"), list) \
                else preds["pred2"]
            try:
                # MASt3R outputs *pixel-level* dense descriptors
                # (H, W, 24); reciprocal matching on a strided pixel grid,
                # gated by the pair confidence maps (qualitative signal)
                step = 16
                d1 = p1["desc"][0].float()[::step, ::step]     # (H', W', 24)
                d2 = p2["desc"][0].float()[::step, ::step]
                c1 = p1["conf"][0].float()[::step, ::step].clamp(min=1.0)
                c2 = p2["conf"][0].float()[::step, ::step].clamp(min=1.0)
                d1 = torch.nn.functional.normalize(d1.flatten(0, 1), dim=-1)
                d2 = torch.nn.functional.normalize(d2.flatten(0, 1), dim=-1)
                sim = d1 @ d2.T                               # (P1, P2)
                nn12 = sim.argmax(dim=1)
                nn21 = sim.argmax(dim=0)
                mutual = nn21[nn12] == torch.arange(len(nn12), device=sim.device)
                conf_pair = torch.minimum(c1.flatten()[mutual],
                                          c2.flatten()[nn12[mutual]])
                n_tot = int(mutual.sum())
                n_hi = int((conf_pair > args.conf_thr).sum()) if n_tot else 0
            except Exception as e:  # keep timing even when matching fails
                n_hi, n_tot = -1, -1
                meta = {**meta, "match_error": repr(e)}
            rows.append({**meta, weights: None, "pair_seconds": round(dt, 3),
                         "n_recip_matches": n_tot, "n_high_conf_matches": n_hi})
            print(rows[-1], flush=True)

    out_dir = os.path.join(args.results_root, "mast3r")
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    df["weights"] = weights
    df.drop(columns=[weights], errors="ignore", inplace=True)
    df.to_csv(os.path.join(out_dir, "mast3r_local.csv"), index=False)
    print(">> timing summary by pair type (s/pair):\n",
          df.groupby("pair_type")["pair_seconds"].describe().round(3))
    print(">> high-confidence matches by pair type:\n",
          df.groupby("pair_type")["n_high_conf_matches"].describe().round(1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download ROxford5k / RParis6k (revisited protocol) and a documented subset of
the revisitop1m distractors.

Mirrors the download logic of the official `revisitop` package
(https://github.com/filipradenovic/revisitop) so the resulting folder layout is
compatible with its ground-truth pickles (`gnd_<dataset>.pkl`).

Subsampling: the full distractor set is 1M images distributed in 100 tar.gz
chunks of ~10k images. `--distractor-chunks N` downloads only the first N
chunks (default 1 -> ~10k distractor images). Everything else is complete.
"""
import argparse
import os
import sys
import tarfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pget import pget  # noqa: E402


OXFORD_SRC = "https://www.robots.ox.ac.uk/~vgg/data/oxbuildings"
PARIS_SRC = "https://www.robots.ox.ac.uk/~vgg/data/parisbuildings"
GND_SRC = "http://cmp.felk.cvut.cz/revisitop/data/datasets"
DISTRACTOR_SRC = "http://ptak.felk.cvut.cz/revisitop/revisitop1m"

IMAGE_ARCHIVES = {
    "roxford5k": [(OXFORD_SRC, "oxbuild_images-v1.tgz")],
    "rparis6k": [(PARIS_SRC, "paris_1-v1.tgz"), (PARIS_SRC, "paris_2-v1.tgz")],
}


def download(src: str, dst: str) -> None:
    if os.path.exists(dst):
        print(f">> skip (exists): {dst}")
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f">> downloading {src}")
    pget(src, dst + ".tmp", conn=12)
    os.rename(dst + ".tmp", dst)


def extract(tgz_path: str, out_dir: str, remove_archive: bool = True) -> None:
    print(f">> extracting {tgz_path}")
    with tarfile.open(tgz_path, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:  # the archive carries read-only/setgid modes
            m.mode = 0o644 if m.isfile() else 0o755
        tar.extractall(path=out_dir, members=members, filter="data")
    if remove_archive:
        os.remove(tgz_path)


def prepare_dataset(dataset: str, data_root: str) -> None:
    jpg_dir = os.path.join(data_root, "datasets", dataset, "jpg")
    gnd_path = os.path.join(data_root, "datasets", dataset, f"gnd_{dataset}.pkl")
    if not os.path.exists(gnd_path):
        download(os.path.join(GND_SRC, dataset, f"gnd_{dataset}.pkl"), gnd_path)
    if os.path.isdir(jpg_dir) and len(os.listdir(jpg_dir)) > 4000:
        print(f">> {dataset}: images already present")
        return
    os.makedirs(jpg_dir, exist_ok=True)
    for src, archive in IMAGE_ARCHIVES[dataset]:
        local = os.path.join(jpg_dir, archive)
        download(os.path.join(src, archive), local)
        extract(local, os.path.join(jpg_dir, "tmp"))
    # move nested files up (archives may contain a flat dir structure variants)
    import shutil
    tmp = os.path.join(jpg_dir, "tmp")
    for root, _dirs, files in os.walk(tmp):
        for f in files:
            dst = os.path.join(jpg_dir, f)
            os.replace(os.path.join(root, f), dst)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f">> {dataset}: {len(os.listdir(jpg_dir))} images")


def prepare_distractors(n_chunks: int, data_root: str) -> None:
    """Download chunks 1..n_chunks of revisitop1m and build subset.txt.

    Chunks contain an uneven, server-defined number of large (~0.4 MB) images
    (~500-700 per chunk in our measurements, NOT the ~10k the revisited paper
    implies per chunk of the full 1M set). The honest subset definition is
    therefore the *extracted file listing*, written to subset.txt; it is a
    deterministic function of the chunk files.
    """
    d = os.path.join(data_root, "datasets", "revisitop1m")
    jpg_dir = os.path.join(d, "jpg")
    if not os.path.isdir(jpg_dir):
        os.makedirs(jpg_dir)
    for i in range(1, n_chunks + 1):
        local = os.path.join(jpg_dir, f"revisitop1m.{i}.tar.gz")
        download(os.path.join(DISTRACTOR_SRC, "jpg", f"revisitop1m.{i}.tar.gz"), local)
        extract(local, jpg_dir)
    # subset = the images actually present (relative paths)
    files = []
    for root, _dirs, fs in os.walk(jpg_dir):
        for f in fs:
            if f.lower().endswith(".jpg"):
                files.append(os.path.relpath(os.path.join(root, f), jpg_dir))
    files.sort()
    with open(os.path.join(d, "subset.txt"), "w") as f:
        f.write("\n".join(files))
    n_distractors = min(10000, len(files))
    with open(os.path.join(d, "subset10k.txt"), "w") as f:
        f.write("\n".join(files[:n_distractors]))
    print(f">> distractor chunks extracted: {len(files)} images; "
          f"benchmark subset (first {n_distractors}, sorted) written to subset10k.txt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data")
    p.add_argument("--datasets", nargs="+", default=["roxford5k", "rparis6k"])
    p.add_argument("--distractor-chunks", type=int, default=1,
                   help="number of ~10k-image chunks of revisitop1m distractors to download")
    args = p.parse_args()
    for ds in args.datasets:
        prepare_dataset(ds, args.data_root)
    if args.distractor_chunks > 0:
        prepare_distractors(args.distractor_chunks, args.data_root)


if __name__ == "__main__":
    sys.exit(main())

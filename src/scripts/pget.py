#!/usr/bin/env python3
"""Parallel ranged HTTP downloader (stdlib only).

The dataset servers (robots.ox.ac.uk mirrors) throttle per connection; this
tool fetches many byte ranges concurrently to make full-dataset downloads
practical. Used by scripts/download_data.py.

Usage: python -m scripts.pget URL OUTPUT [--conn 8] [--chunk-mb 16]
"""
import argparse
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


def get_total_size(url: str) -> int:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req) as r:
        return int(r.headers["Content-Length"])


def fetch_chunk(url: str, start: int, end: int, fd: int, tries: int = 5):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end - start + 1}")
            os.pwrite(fd, data, start)
            return len(data)
        except Exception:  # retry with backoff
            time.sleep(1.5 * (attempt + 1))
    raise IOError(f"chunk {start}-{end} failed after {tries} tries")


def pget(url: str, out: str, conn: int = 8, chunk_mb: int = 16, quiet: bool = False):
    total = get_total_size(url)
    chunk = chunk_mb * 1024 * 1024
    ranges = [(i, min(i + chunk - 1, total - 1)) for i in range(0, total, chunk)]
    fd = os.open(out, os.O_CREAT | os.O_WRONLY, 0o644)
    os.ftruncate(fd, total)
    done = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conn) as ex:
        futs = {ex.submit(fetch_chunk, url, s, e, fd): (s, e) for s, e in ranges}
        for fut in as_completed(futs):
            done += fut.result()
            if not quiet:
                el = time.perf_counter() - t0
                print(f"\r  {out}: {done/1e6:.0f}/{total/1e6:.0f} MB "
                      f"({done/el/1e6:.1f} MB/s)", end="", flush=True)
    os.close(fd)
    if not quiet:
        print()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--conn", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=16)
    args = ap.parse_args()
    t0 = time.perf_counter()
    pget(args.url, args.out, conn=args.conn, chunk_mb=args.chunk_mb)
    print(f"downloaded {args.out} in {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())

"""Revisited Oxford/Paris evaluation protocol (mAP, P@k, recall@k).

compute_ap / compute_map replicate the official `revisitop` implementation
(https://github.com/filipradenovic/revisitop) so our numbers are directly
comparable to published revisited-protocol results.

Protocol semantics:
- Easy   : ok = easy positives,  junk = junk + hard positives
- Medium : ok = easy + hard       junk = junk
- Hard    : ok = hard positives,  junk = junk + easy positives
Junk images stay in the ranked list; compute_map discounts their effect.
"""
from typing import Dict, List

import numpy as np


def compute_ap(ranks: np.ndarray, nres: int) -> float:
    """AP for zero-based ranks of positive images (official revisitop code)."""
    nimgranks = len(ranks)
    ap = 0.0
    recall_step = 1.0 / nres
    for j in np.arange(nimgranks):
        rank = ranks[j]
        precision_0 = 1.0 if rank == 0 else float(j) / rank
        precision_1 = float(j + 1) / (rank + 1)
        ap += (precision_0 + precision_1) * recall_step / 2.0
    return ap


def compute_map(ranks: np.ndarray, gnd: List[Dict], kappas=(1, 5, 10)):
    """ranks: (db_size, nq) zero-based ranked image indices. Official logic."""
    map_ = 0.0
    nq = len(gnd)
    if nq == 0:
        return 0.0, np.zeros(len(kappas)), 0
    aps = np.zeros(nq)
    pr = np.zeros(len(kappas))
    prs = np.zeros((nq, len(kappas)))
    nempty = 0
    for i in np.arange(nq):
        qgnd = np.array(gnd[i]["ok"])
        if qgnd.shape[0] == 0:
            aps[i] = np.nan
            prs[i, :] = np.nan
            nempty += 1
            continue
        qgndj = np.array(gnd[i]["junk"])
        pos = np.arange(ranks.shape[0])[np.isin(ranks[:, i], qgnd)]
        junk = np.arange(ranks.shape[0])[np.isin(ranks[:, i], qgndj)]
        k = 0
        ij = 0
        if len(junk):
            ip = 0
            while ip < len(pos):
                while ij < len(junk) and pos[ip] > junk[ij]:
                    k += 1
                    ij += 1
                pos[ip] = pos[ip] - k
                ip += 1
        ap = compute_ap(pos, len(qgnd))
        map_ = map_ + ap
        aps[i] = ap
        pos = pos + 1
        for j in np.arange(len(kappas)):
            kq = min(max(1, pos.max() if len(pos) else 1), int(kappas[j]))
            prs[i, j] = (pos <= kq).sum() / kq
        pr = pr + prs[i, :]
    map_ = map_ / (nq - nempty)
    pr = pr / (nq - nempty)
    return map_, pr, nempty


def recall_at_k(ranks: np.ndarray, positives: List[np.ndarray],
                ks=(1, 5, 10, 100)) -> np.ndarray:
    """mean recall@k = fraction of a query's positives found in the top-k.

    Junk handling: junk images are ignored for recall (neither counted as
    found nor as retrieved). Queries without positives are skipped.
    """
    out = np.zeros(len(ks))
    used = 0
    for qi in range(ranks.shape[1]):
        pos = positives[qi]
        if len(pos) == 0:
            continue
        topk_sets = {k: set(ranks[:k, qi].tolist()) for k in ks}
        for j, k in enumerate(ks):
            found = len(pos.intersection(topk_sets[k])) if isinstance(pos, set) \
                else len(set(pos.tolist()) & topk_sets[k])
            out[j] += found / len(pos)
        used += 1
    return out / max(used, 1)


def build_protocol_gnd(gnd, protocol: str):
    """Build the (ok, junk) structure per query for E/M/H revisited protocol."""
    out = []
    for q in gnd:
        if protocol == "easy":
            out.append({"ok": np.array(q.ok), "junk": np.array(q.junk + q.hard)})
        elif protocol == "medium":
            out.append({"ok": np.array(q.ok + q.hard), "junk": np.array(q.junk)})
        elif protocol == "hard":
            out.append({"ok": np.array(q.hard), "junk": np.array(q.junk + q.ok)})
        else:
            raise ValueError(protocol)
    return out

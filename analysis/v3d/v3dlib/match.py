"""Object matching between two 3D runs with the same phases (particle ID = Lagrangian index
i + n (j + n k)).

* Tracer matching (as analysis/v4/v4lib/matching.py, in 3D): the partner is the branch sharing
  most most-bound tracer IDs (>= MIN_SHARED; ties by larger M_peak); otherwise the nearest
  branch whose tracer Lagrangian centroid lies within 0.5 R_L (R_L = (3 M_peak / (4 pi n_bar))^(1/3))
  and within a factor 3 in M_peak. Surviving branches are tried before disrupted ones.
* Group pairing by shared particles: for FoF groups, the mutual-best pair by number of shared
  particle IDs (from the a = 1 ID maps).
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "v4"))
from v4lib.matching import _shared_best  # noqa: E402  (dimension-agnostic, reused unchanged)

MIN_SHARED = 2
METHOD_NONE, METHOD_IDS, METHOD_LAGR = 0, 1, 2


def lattice_xyz(ids, n_side, box):
    ids = np.asarray(ids, np.int64)
    d = box / n_side
    return np.stack([(ids % n_side + 0.5) * d, ((ids // n_side) % n_side + 0.5) * d, (ids // (n_side * n_side) + 0.5) * d], -1)


def lag_centroid(tr, n_side, box):
    """Periodic mean Lagrangian position (n, 3) of tracer sets tr (n, k), -1 entries ignored."""
    tr = np.asarray(tr, np.int64)
    ok = tr >= 0
    q = lattice_xyz(np.where(ok, tr, 0), n_side, box) * (2 * np.pi / box)
    cnt = np.maximum(ok.sum(1), 1)[:, None]
    s = (np.sin(q) * ok[..., None]).sum(1) / cnt
    c = (np.cos(q) * ok[..., None]).sum(1) / cnt
    return (np.arctan2(s, c) * box / (2 * np.pi)) % box


def _nearest(ca, ma, cb, mb, box, nbar):
    out = np.full(len(ca), -1, np.int64)
    if len(cb) == 0:
        return out
    for i in range(len(ca)):
        rad = 0.5 * (3 * ma[i] / (4 * np.pi * nbar)) ** (1 / 3)
        d = (cb - ca[i] + box / 2) % box - box / 2
        r = np.sqrt((d * d).sum(1))
        ok = (r < rad) & (mb > ma[i] / 3) & (mb < ma[i] * 3)
        if ok.any():
            out[i] = np.where(ok)[0][np.argmin(r[ok])]
    return out


def match(tr_a, m_a, tr_b, m_b, surv_b, n_side, box, fallback=True):
    """Partner in B of every object of A: (index into B or -1, method, shared IDs)."""
    na = len(tr_a)
    partner = np.full(na, -1, np.int64)
    method = np.zeros(na, np.int8)
    nsh = np.zeros(na, np.int64)
    nbar = n_side ** 3 / box ** 3
    todo = np.arange(na)
    cen_a = lag_centroid(tr_a, n_side, box) if (fallback and na) else None
    m_a, m_b = np.asarray(m_a, float), np.asarray(m_b, float)
    for tier in (True, False):
        sel = np.where(np.asarray(surv_b, bool) == tier)[0]
        if len(sel) == 0 or len(todo) == 0:
            continue
        b, n = _shared_best(tr_a[todo], tr_b[sel], m_b[sel])
        good = (b >= 0) & (n >= MIN_SHARED)
        partner[todo[good]] = sel[b[good]]
        method[todo[good]] = METHOD_IDS
        nsh[todo[good]] = n[good]
        rest = todo[~good]
        if fallback and len(rest):
            nb = _nearest(cen_a[rest], m_a[rest], lag_centroid(tr_b[sel], n_side, box), m_b[sel], box, nbar)
            g2 = nb >= 0
            partner[rest[g2]] = sel[nb[g2]]
            method[rest[g2]] = METHOD_LAGR
            rest = rest[~g2]
        todo = rest
    return partner, method, nsh


def pair_groups_by_particles(gof_a, gof_b, n_a, n_b):
    """Mutual-best pairing of FoF groups by shared particle IDs.

    gof_*: group index per particle ID (-1 none). Returns (partner in B per A group or -1,
    shared fraction of the A group)."""
    k = (gof_a >= 0) & (gof_b >= 0)
    ga, gb = gof_a[k], gof_b[k]
    key = ga * np.int64(n_b) + gb
    uk, cnt = np.unique(key, return_counts=True)
    ua, ub = uk // n_b, uk % n_b
    best_a = np.full(n_a, -1, np.int64); cnt_a = np.zeros(n_a, np.int64)
    o = np.lexsort((-ub, cnt, ua))           # last per ua = largest count (ties: smaller ub)
    last = np.r_[ua[o][1:] != ua[o][:-1], True] if len(o) else np.zeros(0, bool)
    best_a[ua[o][last]] = ub[o][last]; cnt_a[ua[o][last]] = cnt[o][last]
    best_b = np.full(n_b, -1, np.int64)
    o2 = np.lexsort((-ua, cnt, ub))
    last2 = np.r_[ub[o2][1:] != ub[o2][:-1], True] if len(o2) else np.zeros(0, bool)
    best_b[ub[o2][last2]] = ua[o2][last2]
    mutual = (best_a >= 0) & (best_b[np.maximum(best_a, 0)] == np.arange(n_a))
    partner = np.where(mutual, best_a, -1)
    size_a = np.bincount(gof_a[gof_a >= 0], minlength=n_a)
    return partner, np.where(mutual, cnt_a / np.maximum(size_a, 1), 0.0)

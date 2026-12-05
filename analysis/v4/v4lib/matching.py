"""Object-by-object matching between two runs that share initial phases.

Follows review/excess/excess_match.py, vectorised:
  primary  : shared most-bound tracer IDs (particle ID = Lagrangian lattice index, stable between
             runs); the partner is the branch with the most shared IDs (>= MIN_SHARED), ties broken
             by the larger M_peak;
  fallback : objects with fewer shared IDs are matched by the Lagrangian centroid of their tracers
             to the nearest branch within 0.5 R_L (R_L = sqrt(M_peak / (pi * sigma_bar))) and a
             factor 3 in M_peak;
  tiers    : surviving (a = 1) branches of the other run are tried first, then disrupted ones,
             because disrupted progenitors that merged INTO a survivor share its core particles.
"""
import numpy as np

MIN_SHARED = 2
METHOD_NONE, METHOD_IDS, METHOD_LAGR = 0, 1, 2


def lag_centroid(tr, lattice, box):
    """Periodic mean Lagrangian position of tracer sets tr (n, k); entries < 0 are ignored."""
    ok = tr >= 0
    th = 2 * np.pi / box
    qx = ((tr % lattice) + 0.5) * box / lattice * th
    qy = ((tr // lattice) + 0.5) * box / lattice * th
    n = np.maximum(ok.sum(1), 1)
    cx = np.arctan2((np.sin(qx) * ok).sum(1) / n, (np.cos(qx) * ok).sum(1) / n) / th % box
    cy = np.arctan2((np.sin(qy) * ok).sum(1) / n, (np.cos(qy) * ok).sum(1) / n) / th % box
    return cx, cy


def _shared_best(tr_a, tr_b, mpeak_b):
    """For each row of tr_a: index of the row of tr_b sharing most IDs, and that number."""
    na, nb = len(tr_a), len(tr_b)
    best = np.full(na, -1, np.int64)
    nshared = np.zeros(na, np.int64)
    if na == 0 or nb == 0:
        return best, nshared
    pb = tr_b.ravel()
    ob = np.repeat(np.arange(nb), tr_b.shape[1])
    k = pb >= 0
    pb, ob = pb[k], ob[k]
    o = np.argsort(pb, kind="stable")
    pb, ob = pb[o], ob[o]
    pa = tr_a.ravel()
    oa = np.repeat(np.arange(na), tr_a.shape[1])
    k = pa >= 0
    pa, oa = pa[k], oa[k]
    lo = np.searchsorted(pb, pa, "left")
    hi = np.searchsorted(pb, pa, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return best, nshared
    ia = np.repeat(oa, cnt)
    # positions lo..hi-1 for every query
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ib = ob[np.repeat(lo, cnt) + off]
    key = ia.astype(np.int64) * nb + ib
    uk, c = np.unique(key, return_counts=True)
    ua, ub = uk // nb, uk % nb
    # sort so that the best candidate of each a comes last: by a, then count, then M_peak of b
    o = np.lexsort((mpeak_b[ub], c, ua))
    ua, ub, c = ua[o], ub[o], c[o]
    last = np.r_[ua[1:] != ua[:-1], True]
    best[ua[last]] = ub[last]
    nshared[ua[last]] = c[last]
    return best, nshared


def _nearest(cx_a, cy_a, m_a, cx_b, cy_b, m_b, box, sigbar, cell=4.0):
    """Lagrangian fallback: nearest b within 0.5 R_L(a) and a factor 3 in mass; -1 if none."""
    out = np.full(len(cx_a), -1, np.int64)
    if len(cx_b) == 0 or len(cx_a) == 0:
        return out
    ng = max(int(box / cell), 1)
    cs = box / ng
    gb = (np.floor(cx_b / cs).astype(np.int64) % ng) * ng + (np.floor(cy_b / cs).astype(np.int64) % ng)
    o = np.argsort(gb, kind="stable")
    gs = gb[o]
    start = np.searchsorted(gs, np.arange(ng * ng), "left")
    end = np.searchsorted(gs, np.arange(ng * ng), "right")
    for i in range(len(cx_a)):
        rad = 0.5 * np.sqrt(m_a[i] / (np.pi * sigbar))
        nc = int(np.ceil(rad / cs))
        if 2 * nc + 1 >= ng:
            cand = np.arange(len(cx_b))
        else:
            ix, iy = int(cx_a[i] // cs), int(cy_a[i] // cs)
            parts = []
            for dx in range(-nc, nc + 1):
                for dy in range(-nc, nc + 1):
                    g = ((ix + dx) % ng) * ng + ((iy + dy) % ng)
                    if end[g] > start[g]:
                        parts.append(o[start[g]:end[g]])
            if not parts:
                continue
            cand = np.concatenate(parts)
        ddx = (cx_b[cand] - cx_a[i] + box / 2) % box - box / 2
        ddy = (cy_b[cand] - cy_a[i] + box / 2) % box - box / 2
        d = np.hypot(ddx, ddy)
        ok = (d < rad) & (m_b[cand] > m_a[i] / 3) & (m_b[cand] < m_a[i] * 3)
        if ok.any():
            out[i] = cand[ok][np.argmin(d[ok])]
    return out


def match(tr_a, mpeak_a, tr_b, mpeak_b, surv_b, lattice, box, fallback=True):
    """Partner in B of every object of A.

    tr_*: (n, k) int64 tracer IDs (-1 padded); mpeak_*: masses in particles; surv_b: bool.
    Returns (partner index into B or -1, method code, number of shared IDs).
    """
    na = len(tr_a)
    partner = np.full(na, -1, np.int64)
    method = np.zeros(na, np.int8)
    nsh = np.zeros(na, np.int64)
    sigbar = lattice ** 2 / box ** 2
    todo = np.arange(na)
    cen_a = lag_centroid(tr_a, lattice, box) if fallback else None
    for tier in (True, False):
        sel = np.where(np.asarray(surv_b, bool) == tier)[0]
        if len(sel) == 0 or len(todo) == 0:
            continue
        b, n = _shared_best(tr_a[todo], tr_b[sel], np.asarray(mpeak_b, float)[sel])
        good = (b >= 0) & (n >= MIN_SHARED)
        partner[todo[good]] = sel[b[good]]
        method[todo[good]] = METHOD_IDS
        nsh[todo[good]] = n[good]
        rest = todo[~good]
        if fallback and len(rest):
            cxb, cyb = lag_centroid(tr_b[sel], lattice, box)
            nb = _nearest(cen_a[0][rest], cen_a[1][rest], np.asarray(mpeak_a, float)[rest], cxb, cyb,
                          np.asarray(mpeak_b, float)[sel], box, sigbar)
            g2 = nb >= 0
            partner[rest[g2]] = sel[nb[g2]]
            method[rest[g2]] = METHOD_LAGR
            rest = rest[~g2]
        todo = rest
    return partner, method, nsh

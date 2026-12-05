"""Estimators for v5.

double_ratio      per-object double ratio r_i = (A_W,i / A_C,i) / (B_W,i / B_C,i) on ONE set of matched
                  pairs (e.g. A = exclusive, B = FoF mass), median of ln r_i, paired bootstrap over
                  objects and over spatial blocks (a pair is resampled as a whole, so numerator and
                  denominator move together), percentile intervals, sign and signed-rank tests.
gate_*            reporting rules: n >= MIN_N, non-zero error, bracketed quantiles
                  (status ok, frac_bracketed >= 0.95, point estimate inside its own interval).
gls_universality  covariance-aware test that suppression curves of several models coincide in
                  M/M_hm, from bootstrap replicates that share the resampling units across models
                  (paired); plus a 1-dof linear drift in log10 M_hm, with a paired-bootstrap error.
holm              Holm-Bonferroni adjusted p-values.
seed_trend        per-seed drift statistics combined across independent seeds (t test).
"""
import math
import numpy as np

MIN_N = 10            # minimum number of objects / CDM counts for any published estimate
MIN_FRAC_BRACKETED = 0.95


# ----------------------------------------------------------------------------- small helpers
def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def norm_sf(z):
    """Upper tail of the standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def binom_two_sided_p(k, n):
    """Exact two-sided sign-test p-value for k successes of n at p = 1/2."""
    if n == 0:
        return None
    k = min(k, n - k)
    # P(X <= k) with X ~ Bin(n, 1/2), computed in log space
    lp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(lp)
    cdf = math.exp(m) * sum(math.exp(v - m) for v in lp)
    return min(1.0, 2.0 * cdf)


def wilcoxon_p(x):
    """Two-sided Wilcoxon signed-rank p-value (normal approximation with tie correction) for
    median(x) = 0. Zeros are dropped."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x != 0)]
    n = len(x)
    if n < 5:
        return None
    a = np.abs(x)
    o = np.argsort(a, kind="stable")
    ranks = np.empty(n)
    sa = a[o]
    i = 0
    while i < n:            # average ranks of ties
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[o[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    wp = ranks[x > 0].sum()
    mu = n * (n + 1) / 4.0
    _, cnt = np.unique(sa, return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - (cnt ** 3 - cnt).sum() / 48.0
    if var <= 0:
        return None
    z = (wp - mu) / math.sqrt(var)
    return min(1.0, 2.0 * norm_sf(abs(z)))


def weighted_medians(v_sorted, w):
    """Weighted median of the sorted values v_sorted for each row of weights w (n_rep, n).
    With integer multiplicities this equals np.median of the expanded sample."""
    w = np.asarray(w, float)
    cw = np.cumsum(w, axis=1)
    tot = cw[:, -1:]
    half = 0.5 * tot
    lo = (cw < half - 1e-9).sum(1)              # first index with cum >= half
    lo = np.minimum(lo, len(v_sorted) - 1)
    exact = np.abs(np.take_along_axis(cw, lo[:, None], 1)[:, 0] - half[:, 0]) < 1e-9
    # if the cumulative weight hits exactly one half, average with the next value of positive weight
    nxt = lo.copy()
    for r in np.where(exact)[0]:
        k = lo[r] + 1
        while k < len(v_sorted) and w[r, k] == 0:
            k += 1
        nxt[r] = min(k, len(v_sorted) - 1)
    return 0.5 * (v_sorted[lo] + v_sorted[nxt])


def unit_weights(rng, units, n_boot):
    """Per-object bootstrap weights (n_boot, n_obj) from resampling the distinct units with
    replacement (block bootstrap); units = None resamples objects."""
    units = np.arange(0) if units is None else np.asarray(units)
    if units.size == 0:
        raise ValueError("units required")
    uu, inv = np.unique(units, return_inverse=True)
    idx = rng.integers(0, len(uu), size=(n_boot, len(uu)))
    m = np.zeros((n_boot, len(uu)))
    np.add.at(m, (np.repeat(np.arange(n_boot), len(uu)), idx.ravel()), 1.0)
    return m[:, inv]


def median_with_boot(lr, rng, n_boot=2000, units=None):
    """Median of lr with object and (optional) block bootstrap percentiles (in ln units)."""
    lr = np.asarray(lr, float)
    o = np.argsort(lr, kind="stable")
    v = lr[o]
    out = {}
    for tag, u in (("obj", np.arange(len(lr))), ("block", units)):
        if u is None:
            continue
        w = unit_weights(rng, np.asarray(u)[o], n_boot)
        bm = weighted_medians(v, w)
        p = np.percentile(bm, [16, 84, 2.5, 97.5])
        out[tag] = dict(lo=float(p[0]), hi=float(p[1]), lo95=float(p[2]), hi95=float(p[3]), sd=float(bm.std(ddof=1)),
                        n_units=int(len(np.unique(u))))
    return float(np.median(lr)), out


def double_ratio(aW, bW, aC, bC, rng, n_boot=2000, units=None, min_n=MIN_N):
    """Per-object double ratio r_i = (aW/aC)/(bW/bC) on one set of pairs.

    Returns median r (exp of the median ln r) with 16-84 / 2.5-97.5 percentile intervals from a
    paired bootstrap over objects ('obj') and, if units is given, over spatial blocks ('block');
    'lo'/'hi' are the wider of the two. Also: mean ln r, the ratio of the two single-definition
    medians on the same pairs (the v4 estimator), the fraction with r > 1, sign-test and
    Wilcoxon p-values for median ln r = 0. Estimates with n < min_n are suppressed.
    """
    aW, bW, aC, bC = (np.asarray(x, float) for x in (aW, bW, aC, bC))
    ok = (aW > 0) & (bW > 0) & (aC > 0) & (bC > 0)
    ok &= np.isfinite(aW) & np.isfinite(bW) & np.isfinite(aC) & np.isfinite(bC)
    n = int(ok.sum())
    out = dict(n=n)
    if units is not None:
        units = np.asarray(units)[ok]
        out["n_units"] = int(len(np.unique(units)))
    if n < min_n:
        out.update(status=f"suppressed: n < {min_n}", ratio=None)
        return out
    la = np.log(aW[ok] / aC[ok])
    lb = np.log(bW[ok] / bC[ok])
    lr = la - lb
    m, bs = median_with_boot(lr, rng, n_boot, units)
    lo = min(b["lo"] for b in bs.values()); hi = max(b["hi"] for b in bs.values())
    lo95 = min(b["lo95"] for b in bs.values()); hi95 = max(b["hi95"] for b in bs.values())
    kpos = int((lr > 0).sum()); knz = int((lr != 0).sum())
    out.update(status="ok", ratio=math.exp(m), lo=math.exp(lo), hi=math.exp(hi), lo95=math.exp(lo95), hi95=math.exp(hi95),
               ln_median=m, ln_lo=lo, ln_hi=hi, err_ln_halfwidth=0.5 * (hi - lo),
               boot={k: {kk: (math.exp(vv) if kk in ("lo", "hi", "lo95", "hi95") else vv) for kk, vv in b.items()} for k, b in bs.items()},
               mean_ln=float(lr.mean()), ratio_of_medians=math.exp(float(np.median(la) - np.median(lb))),
               median_a=math.exp(float(np.median(la))), median_b=math.exp(float(np.median(lb))),
               frac_gt_1=float(kpos / n), sign_test_p=binom_two_sided_p(kpos, knz), wilcoxon_p=wilcoxon_p(lr),
               bracketed=bool(lo <= m <= hi))
    return out


def shift(aW, aC, rng, n_boot=2000, units=None, min_n=MIN_N):
    """Per-object single-definition shift median(aW/aC): double_ratio with b = 1."""
    one = np.ones(len(np.asarray(aW)))
    return double_ratio(aW, one, aC, one, rng, n_boot, units, min_n)


# ----------------------------------------------------------------------------- reporting gates
def gate_value(n, err=None, min_n=MIN_N):
    """(publish?, reason) for a ratio-like estimate with n objects and error err."""
    if n is None or n < min_n:
        return False, f"n={n} < {min_n}"
    if err is not None and not (err > 0):
        return False, "zero or undefined error"
    return True, "ok"


def gate_quantile(q, n_cdm=None, min_n=MIN_N, min_frac=MIN_FRAC_BRACKETED):
    """(publish?, reason) for an isotonic quantile summary dict (best, lo, hi, status,
    frac_bracketed). The point estimate must exist, the bootstrap must bracket the level in at
    least min_frac of the replicates, the point estimate must lie inside its own 16-84 interval,
    the interval must have non-zero width, and the CDM sample must have >= min_n objects."""
    if not q:
        return False, "missing"
    if q.get("status", "ok") != "ok" or q.get("best") is None:
        return False, f"status {q.get('status')}"
    fb = q.get("frac_bracketed")
    if fb is None or fb < min_frac:
        return False, f"frac_bracketed {fb} < {min_frac}"
    lo, hi = q.get("lo"), q.get("hi")
    if lo is None or hi is None or not hi > lo:
        return False, "zero-width or missing interval"
    if not (lo <= q["best"] <= hi):
        return False, "point estimate outside its own 16-84 interval"
    if n_cdm is not None and n_cdm < min_n:
        return False, f"n_cdm={n_cdm} < {min_n}"
    return True, "ok"


# ----------------------------------------------------------------------------- universality
def _pinv_psd(C, rtol=1e-8):
    w, V = np.linalg.eigh(0.5 * (C + C.T))
    keep = w > rtol * max(w.max(), 1e-300)
    return (V[:, keep] / w[keep]) @ V[:, keep].T, int(keep.sum())


def gls_universality(curves, t, n_boot_min=200):
    """Covariance-aware universality test.

    curves: list over models of dicts with 'y' (n_bins,), 'yb' (n_boot, n_bins) bootstrap
            replicates made with the SAME unit multiplicities for every model, and 'use'
            (n_bins,) bool (bins entering the test).
    t:      covariate per model (e.g. log10 M_hm).
    H0 (collapse): y_mj = f_j.  H1 (drift): y_mj = f_j + beta (t_m - tbar).
    Covariance from the joint replicates (cross-model covariances included); pseudo-inverse
    with the Hartlap factor. Returns chi2/dof/p of the collapse, the GLS beta with its error and
    z, and a paired-bootstrap z for an equal-weight slope estimator.
    """
    t = np.asarray(t, float)
    rows = [(m, j) for m, c in enumerate(curves) for j in np.where(c["use"])[0]]
    if not rows:
        return dict(status="no bins")
    bins = sorted({j for _, j in rows})
    # keep bins shared by at least two models
    cnt = {j: sum(1 for _, jj in rows if jj == j) for j in bins}
    rows = [(m, j) for m, j in rows if cnt[j] >= 2]
    bins = sorted({j for _, j in rows})
    if len(rows) < 3:
        return dict(status="too few shared bins")
    y = np.array([curves[m]["y"][j] for m, j in rows])
    Yb = np.stack([curves[m]["yb"][:, j] for m, j in rows], 1)
    okb = np.all(np.isfinite(Yb), 1)
    Yb = Yb[okb]
    nb, N = Yb.shape
    if nb < n_boot_min:
        return dict(status=f"only {nb} complete replicates")
    C = np.cov(Yb, rowvar=False)
    P, rank = _pinv_psd(C)
    hart = (nb - rank - 2) / (nb - 1)
    P = P * hart
    bi = {j: k for k, j in enumerate(bins)}
    X0 = np.zeros((N, len(bins)))
    for r, (m, j) in enumerate(rows):
        X0[r, bi[j]] = 1.0
    tc = np.array([t[m] for m, _ in rows]); tc = tc - t.mean()
    X1 = np.column_stack([X0, tc])
    out = dict(status="ok", n_entries=N, n_bins=len(bins), n_models=int(len({m for m, _ in rows})), n_boot=nb, rank=rank, hartlap=hart)
    for tag, X in (("collapse", X0), ("drift", X1)):
        A = X.T @ P @ X
        Ai = np.linalg.pinv(A)
        b = Ai @ X.T @ P @ y
        res = y - X @ b
        chi2 = float(res @ P @ res)
        dof = int(min(rank, N) - X.shape[1])
        out[tag] = dict(chi2=chi2, dof=dof, p=chi2_sf(chi2, dof) if dof > 0 else None)
        if tag == "drift":
            out[tag].update(beta=float(b[-1]), beta_err=float(math.sqrt(max(Ai[-1, -1], 0))),
                            z=float(b[-1] / math.sqrt(Ai[-1, -1])) if Ai[-1, -1] > 0 else None)
    out["delta_chi2_drift"] = out["collapse"]["chi2"] - out["drift"]["chi2"]
    # paired-bootstrap slope: fixed diagonal weights, bin fixed effects removed by centring
    var = np.diag(C)
    wdiag = 1.0 / np.maximum(var, 1e-300)

    def slope(v):
        # within-bin centring (weighted), then weighted regression on tc
        num = den = 0.0
        for j in bins:
            k = np.array([r for r, (m, jj) in enumerate(rows) if jj == j])
            ww = wdiag[k]
            vm = (ww * v[k]).sum() / ww.sum()
            tm = (ww * tc[k]).sum() / ww.sum()
            num += (ww * (v[k] - vm) * (tc[k] - tm)).sum()
            den += (ww * (tc[k] - tm) ** 2).sum()
        return num / den if den > 0 else float("nan")

    s0 = slope(y)
    sb = np.array([slope(v) for v in Yb])
    sd = float(np.nanstd(sb, ddof=1))
    out["slope_paired_boot"] = dict(slope=float(s0), sd=sd, z=float(s0 / sd) if sd > 0 else None,
                                    p=2 * norm_sf(abs(s0 / sd)) if sd > 0 else None)
    out["bins"] = [int(j) for j in bins]
    return out


def chi2_sf(x, k):
    """Survival function of chi-square (regularised upper incomplete gamma)."""
    if k <= 0:
        return None
    a, xx = 0.5 * k, 0.5 * x
    if xx <= 0:
        return 1.0
    if xx < a + 1:   # series for P
        s = term = 1.0 / a
        n = 1
        while abs(term) > 1e-15 * abs(s) and n < 10000:
            term *= xx / (a + n); s += term; n += 1
        p = s * math.exp(-xx + a * math.log(xx) - math.lgamma(a))
        return max(0.0, 1.0 - p)
    # continued fraction for Q
    b = xx + 1 - a; c = 1e300; d = 1 / b; h = d
    for i in range(1, 10000):
        an = -i * (i - a); b += 2
        d = an * d + b; d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c; c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d; de = d * c; h *= de
        if abs(de - 1) < 1e-15:
            break
    return min(1.0, h * math.exp(-xx + a * math.log(xx) - math.lgamma(a)))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (None stays None)."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    out = [None] * len(pvals)
    order = sorted(idx, key=lambda i: pvals[i])
    m = len(order)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * pvals[i]))
        out[i] = run
    return out


def seed_trend(values_by_seed):
    """values_by_seed: {seed: statistic} for independent seeds (e.g. a per-seed drift or a
    per-seed difference between two models). One-sample t test of mean = 0."""
    v = np.array([x for x in values_by_seed.values() if x is not None and math.isfinite(x)], float)
    n = len(v)
    if n < 3:
        return dict(n=n, status="fewer than 3 seeds")
    m, sd = float(v.mean()), float(v.std(ddof=1))
    se = sd / math.sqrt(n)
    tval = m / se if se > 0 else None
    return dict(n=n, mean=m, sd=sd, sem=se, t=tval, p_normal_approx=2 * norm_sf(abs(tval)) if tval is not None else None,
                p_t=t_two_sided_p(tval, n - 1) if tval is not None else None, values=[float(x) for x in v])


def t_two_sided_p(tval, dof):
    """Two-sided Student-t p-value via the regularised incomplete beta (continued fraction)."""
    x = dof / (dof + tval * tval)
    return _betainc(0.5 * dof, 0.5, x)


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbeta) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta) * _betacf(b, a, 1 - x) / b


def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c; c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c; c = c if abs(c) > 1e-300 else 1e-300
        de = d * c; h *= de
        if abs(de - 1) < 1e-14:
            break
    return h


# ----------------------------------------------------------------------------- substructure thresholds
def excl_with_threshold(m_central, sat_group, sat_mass, thr_per_group):
    """Exclusive central mass if only satellites with mass >= thr were subtracted: the bound mass
    of the smaller satellites of the group is added back to the central (it is assumed to be
    bound to the central once the satellite is not a separate candidate).
    m_central: (n_groups,) central exclusive mass (<= 0: no bound central, returned unchanged);
    sat_group: group index of every satellite; sat_mass: its bound mass; thr_per_group: (n_groups,)."""
    m_central = np.asarray(m_central, float)
    sat_group = np.asarray(sat_group, np.int64)
    sat_mass = np.asarray(sat_mass, float)
    thr = np.broadcast_to(np.asarray(thr_per_group, float), m_central.shape)
    ok = (sat_group >= 0) & (sat_group < len(m_central))
    g = sat_group[ok]
    small = sat_mass[ok] < thr[g] * (1 - 1e-4)   # tolerance: catalogue masses are rounded (20 m_p -> 19.99999)
    add = np.bincount(g[small], weights=sat_mass[ok][small], minlength=len(m_central))
    return np.where(m_central > 0, m_central + add, m_central)


def fsub_above(fof, sat_group, sat_mass, mu_min):
    """Fraction of each group's FoF mass in satellites with mass >= mu_min * FoF mass."""
    fof = np.asarray(fof, float)
    g = np.asarray(sat_group, np.int64)
    ok = (g >= 0) & (g < len(fof))
    g, m = g[ok], np.asarray(sat_mass, float)[ok]
    big = m >= mu_min * fof[g]
    return np.bincount(g[big], weights=m[big], minlength=len(fof)) / np.maximum(fof, 1e-300)


def combined_median(groups, rng, n_boot=2000, min_n=MIN_N):
    """Seed-combined median of per-object ln ratios.

    groups: list over independent boxes/seeds of (lr, units) arrays (units = spatial blocks).
    Point estimate: median of the pooled lr. Errors: hierarchical paired bootstrap -- resample
    the seeds with replacement, then the blocks within each drawn seed (a pair always moves as a
    whole). With one group this reduces to the block bootstrap. Also returns the per-seed medians
    and their mean +- seed sd (the 'mean of seeds' estimator).
    """
    gs = []
    for lr, u in groups:
        lr = np.asarray(lr, float); u = np.asarray(u)
        ok = np.isfinite(lr)
        if ok.sum():
            gs.append((lr[ok], u[ok]))
    n = int(sum(len(g[0]) for g in gs))
    out = dict(n=n, n_seeds=len(gs))
    if n < min_n or not gs:
        out.update(status=f"suppressed: n < {min_n}", ratio=None)
        return out
    pooled = np.concatenate([g[0] for g in gs])
    m0 = float(np.median(pooled))
    v = np.sort(pooled)
    order = np.argsort(pooled, kind="stable")
    # global object index offsets per group
    offs = np.cumsum([0] + [len(g[0]) for g in gs])
    W = np.zeros((n_boot, n))
    for bi in range(n_boot):
        pick = rng.integers(0, len(gs), len(gs)) if len(gs) > 1 else np.zeros(1, int)
        for gi in pick:
            lr, u = gs[gi]
            uu, inv = np.unique(u, return_inverse=True)
            cnt = np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu)).astype(float)
            W[bi, offs[gi]:offs[gi + 1]] += cnt[inv]
    W = W[:, order]
    keep = W.sum(1) > 0
    bm = weighted_medians(v, W[keep])
    p = np.percentile(bm, [16, 84, 2.5, 97.5])
    per = [float(np.median(g[0])) for g in gs]
    out.update(status="ok", ratio=math.exp(m0), lo=math.exp(p[0]), hi=math.exp(p[1]), lo95=math.exp(p[2]), hi95=math.exp(p[3]),
               bracketed=bool(p[0] <= m0 <= p[1]), per_seed=[math.exp(x) for x in per], n_per_seed=[int(len(g[0])) for g in gs],
               mean_of_seeds=math.exp(float(np.mean(per))),
               seed_sd_ln=float(np.std(per, ddof=1)) if len(per) > 1 else None,
               frac_gt_1=float((pooled > 0).mean()), sign_test_p=binom_two_sided_p(int((pooled > 0).sum()), int((pooled != 0).sum())))
    return out

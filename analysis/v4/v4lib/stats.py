"""Estimators: isotonic quantiles, pair bootstrap, parametric fit in (M50, s, beta), chi-square."""
import math, warnings, zlib
import numpy as np

LEVELS = (0.2, 0.5, 0.8)


# ----------------------------------------------------------------------------- random numbers
def rng_for(seed, label):
    """Independent, reproducible stream for (seed, label)."""
    return np.random.default_rng([int(seed), zlib.crc32(label.encode())])


def boot_weights(rng, n_units, n_boot):
    """Bootstrap multiplicities, shape (n_boot, n_units): each row resamples n_units units."""
    if n_units == 0:
        return np.zeros((n_boot, 0))
    idx = rng.integers(0, n_units, size=(n_boot, n_units))
    w = np.zeros((n_boot, n_units))
    np.add.at(w, (np.repeat(np.arange(n_boot), n_units), idx.ravel()), 1.0)
    return w


# ----------------------------------------------------------------------------- isotonic quantiles
def pava(y, w):
    """Weighted pool-adjacent-violators: the non-decreasing fit to y with weights w."""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(map(float, y), map(float, w)):
        vals.append(yi); wts.append(wi); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1] + 1e-15:
            tot = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / tot if tot > 0 else 0.5 * (vals[-2] + vals[-1])
            vals[-2:] = [v]; wts[-2:] = [tot]; cnt[-2:] = [cnt[-2] + cnt[-1]]
    out = np.empty(len(y))
    i = 0
    for v, k in zip(vals, cnt):
        out[i:i + k] = v
        i += k
    return out


def crossing(lx, f, level):
    """Smallest x at which the non-decreasing curve f(lx) reaches `level` (linear in lx = ln x).

    Returns (ln x, status): status 'ok'; 'below' if the first point is already >= level (the
    crossing lies below the sampled range); 'above' if the curve never reaches the level.
    """
    if len(f) == 0:
        return float("nan"), "empty"
    if f[0] >= level:
        return float("nan"), "below"
    for i in range(len(f) - 1):
        if f[i] < level <= f[i + 1]:
            t = (level - f[i]) / (f[i + 1] - f[i])
            return float(lx[i] + t * (lx[i + 1] - lx[i])), "ok"
    return float("nan"), "above"


def quantiles_from_counts(xc, n_cdm, n_wdm, levels=LEVELS, norm=1.0):
    """(M_q/M_hm for q in levels, statuses) from binned counts via isotonic regression.

    xc: geometric bin centres in M/M_hm; bins with n_cdm = 0 are skipped; weights = n_cdm.
    norm divides the ratio (e.g. the host-mass ratio).
    """
    n_cdm = np.asarray(n_cdm, float)
    ok = n_cdm > 0
    if ok.sum() < 2:
        return [float("nan")] * len(levels), ["empty"] * len(levels)
    r = np.asarray(n_wdm, float)[ok] / n_cdm[ok] / norm
    f = pava(r, n_cdm[ok])
    lx = np.log(np.asarray(xc, float)[ok])
    q, st = [], []
    for lev in levels:
        v, s = crossing(lx, f, lev)
        q.append(math.exp(v) if s == "ok" else float("nan")); st.append(s)
    return q, st


def summarize(best, boots, status=None):
    """Point estimate with bootstrap percentiles; nan-aware (non-bracketed replicates dropped)."""
    b = np.asarray(boots, float)
    ok = np.isfinite(b)
    out = dict(best=_f(best), n_boot=int(len(b)), frac_bracketed=float(ok.mean()) if len(b) else 0.0)
    if status is not None:
        out["status"] = status
    if ok.sum() >= 10:
        p = np.percentile(b[ok], [16, 84, 2.5, 97.5, 50])
        out.update(lo=float(p[0]), hi=float(p[1]), lo95=float(p[2]), hi95=float(p[3]), boot_median=float(p[4]), sd=float(b[ok].std(ddof=1)))
    else:
        out.update(lo=None, hi=None, lo95=None, hi95=None, boot_median=None, sd=None)
    return out


def _f(x):
    x = float(x)
    return x if math.isfinite(x) else None


def boot_quantiles(xc, C, W, wts, levels=LEVELS, norm_c=None, norm_w=None):
    """Isotonic quantiles with a pair bootstrap.

    C, W: counts per unit and bin, shape (n_units, n_bins); wts: (n_boot, n_units) multiplicities.
    norm_c, norm_w: optional per-unit normalisers (host masses); the ratio is divided by
    sum(norm_w)/sum(norm_c) in the point estimate and in every replicate.
    Returns {level: summary dict} in M/M_hm.
    """
    c0, w0 = C.sum(0), W.sum(0)
    n0 = 1.0 if norm_c is None else norm_w.sum() / norm_c.sum()
    q0, st = quantiles_from_counts(xc, c0, w0, levels, n0)
    cb, wb = wts @ C, wts @ W
    nb = np.ones(len(wts)) if norm_c is None else (wts @ norm_w) / np.maximum(wts @ norm_c, 1e-300)
    qb = np.array([quantiles_from_counts(xc, cb[i], wb[i], levels, nb[i])[0] for i in range(len(wts))]).reshape(len(wts), len(levels))
    return {lev: summarize(q0[k], qb[:, k], st[k]) for k, lev in enumerate(levels)}, qb


def boot_ratio(C, W, wts, norm_c=None, norm_w=None):
    """Binned ratio sum(W)/sum(C) with bootstrap standard deviation; nan where sum(C) = 0."""
    c0, w0 = C.sum(0), W.sum(0)
    n0 = 1.0 if norm_c is None else norm_w.sum() / norm_c.sum()
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r0 = np.where(c0 > 0, w0 / c0, np.nan) / n0
        cb, wb = wts @ C, wts @ W
        nb = np.ones(len(wts)) if norm_c is None else (wts @ norm_w) / np.maximum(wts @ norm_c, 1e-300)
        rb = np.where(cb > 0, wb / cb, np.nan) / nb[:, None]
        err = np.nanstd(rb, axis=0, ddof=1) if len(wts) > 1 else np.full(len(c0), np.nan)
    return r0, err, rb


# ----------------------------------------------------------------------------- chi-square
def _gammainc_lower_reg(a, x):
    """Regularised lower incomplete gamma P(a, x) (series / continued fraction)."""
    if x <= 0:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1:
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(10000):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return s * math.exp(-x + a * math.log(x) - gln)
    b = x + 1 - a
    c = 1e300
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-15:
            break
    return 1.0 - math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(chi2, dof):
    """Survival function of the chi-square distribution."""
    if dof <= 0 or not math.isfinite(chi2):
        return float("nan")
    return max(0.0, 1.0 - _gammainc_lower_reg(0.5 * dof, 0.5 * chi2))


# ----------------------------------------------------------------------------- parametric fit
def nelder_mead(f, x0, step, iters):
    n = len(x0)
    S = [np.array(x0, float)]
    for i in range(n):
        x = np.array(x0, float)
        x[i] += step
        S.append(x)
    V = [f(x) for x in S]
    for _ in range(iters):
        o = np.argsort(V, kind="stable")
        S = [S[i] for i in o]
        V = [V[i] for i in o]
        if abs(V[n] - V[0]) < 1e-10 * (1 + abs(V[0])):
            break
        cen = sum(S[:n]) / n
        pt = lambda t: cen + t * (S[n] - cen)
        xr = pt(-1.0)
        fr = f(xr)
        if fr < V[0]:
            xe = pt(-2.0)
            fe = f(xe)
            S[n], V[n] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < V[n - 1]:
            S[n], V[n] = xr, fr
        else:
            xc = pt(-0.5) if fr < V[n] else pt(0.5)
            fc = f(xc)
            if fc < min(V[n], fr):
                S[n], V[n] = xc, fc
            else:
                for i in range(1, n + 1):
                    S[i] = S[0] + 0.5 * (S[i] - S[0])
                    V[i] = f(S[i])
    i = int(np.argmin(V))
    return S[i], V[i]


BETA_MIN, BETA_MAX = 0.3, 60.0
S_MIN, S_MAX = 0.05, 8.0


def supp(x, m50, s, beta):
    """f(x) = [1 + (alpha/x)^beta]^(-s/beta), x = M/M_hm, with alpha fixed by f(m50) = 1/2.

    s = beta*|gamma| is the low-mass logarithmic slope (f -> (x/alpha)^s), beta the knee sharpness.
    beta -> infinity is a broken power law with a sharp knee at alpha = m50 * 2^(1/s).
    """
    x = np.asarray(x, float)
    # ln alpha = ln m50 + ln(2^(beta/s) - 1)/beta, written to survive large beta/s
    t = beta / s * math.log(2.0)
    lna = math.log(m50) + (t + math.log1p(-math.exp(-t))) / beta
    u = beta * (lna - np.log(x))
    return np.exp(-(s / beta) * np.logaddexp(0.0, u))


def supp_quantile(m50, s, beta, level):
    """x at which supp = level."""
    t = beta / s * math.log(2.0)
    lna = math.log(m50) + (t + math.log1p(-math.exp(-t))) / beta
    tq = -beta / s * math.log(level)
    return math.exp(lna - (tq + math.log1p(-math.exp(-tq))) / beta)


class FitData:
    """Bins (in M/M_hm) with CDM and WDM counts; several models may be stacked."""

    def __init__(self, x_lo, x_hi, n_cdm, n_wdm, slope=-0.9, nsub=6):
        x_lo, x_hi = np.asarray(x_lo, float), np.asarray(x_hi, float)
        self.lo, self.hi = x_lo, x_hi
        t = (np.arange(nsub) + 0.5) / nsub
        self.lx = np.log(x_lo)[:, None] + (np.log(x_hi) - np.log(x_lo))[:, None] * t[None, :]
        w = np.exp(slope * self.lx)
        self.w = w / w.sum(1, keepdims=True)
        self.set_counts(n_cdm, n_wdm)

    def set_counts(self, n_cdm, n_wdm):
        self.nc, self.nw = np.asarray(n_cdm, float), np.asarray(n_wdm, float)

    def fbin(self, m50, s, beta):
        return (self.w * supp(np.exp(self.lx), m50, s, beta)).sum(1)

    def nll(self, p):
        m50, s, beta = unpack(p)
        f = np.clip(self.fbin(m50, s, beta), 1e-12, 1e6)
        q = f / (1 + f)
        return -float((self.nw * np.log(q) + self.nc * np.log1p(-q)).sum())


def unpack(p):
    return (math.exp(min(max(p[0], -9.0), 9.0)),
            min(max(math.exp(min(p[1], 5.0)), S_MIN), S_MAX),
            min(max(math.exp(min(p[2], 6.0)), BETA_MIN), BETA_MAX))


def fit_supp(data, start=None):
    """Maximum conditional-binomial likelihood in (M50, s, beta).  Returns (m50, s, beta, nll)."""
    best = (None, np.inf)
    if start is None:
        for m0 in (0.2, 0.5, 1.5):
            for s0 in (0.6, 1.2):
                for b0 in (1.0, 3.0, 10.0):
                    x, v = nelder_mead(data.nll, [math.log(m0), math.log(s0), math.log(b0)], 0.4, 400)
                    if v < best[1]:
                        best = (x, v)
        x, v = nelder_mead(data.nll, best[0], 0.1, 1500)
    else:
        x, v = nelder_mead(data.nll, [math.log(start[0]), math.log(start[1]), math.log(start[2])], 0.25, 800)
    m50, s, beta = unpack(x)
    return m50, s, beta, v

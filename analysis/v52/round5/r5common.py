"""Shared helpers for the round-5 statistics follow-ups (referee R4 M3.1-M3.3, review v5.2c).
Read-only on every run directory and on the v5.1 caches: a 2D model is loaded from the existing
v5.1 cache when present; on a cache miss it is loaded into a private cache under the round-5 output
directory (never into the shared analysis_v5_work cache)."""
import hashlib, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.normpath(os.path.join(HERE, "..", ".."))
for p in (os.path.join(AN, "v51"), os.path.join(AN, "v3d"), os.path.join(AN, "v4")):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np  # noqa: E402

RUNS = os.environ.get("COSMO_RUNS", r"C:\cosmo-runs")
WORK = os.environ.get("COSMO_WORK", r"D:\cosmo-runs\analysis_v5_work")
OUT = os.path.join(RUNS, "analysis_v52", "round5")
SHARED_CACHE = os.path.join(WORK, "cache")
PRIVATE_CACHE = os.path.join(OUT, "cache")


def load2d_model(d):
    from v51lib import load2d
    d = os.path.abspath(d)
    st = os.stat(os.path.join(d, "subhalos", "branches_a1.000.csv"))
    tag = f"{os.path.realpath(d)}|{st.st_mtime_ns}|{st.st_size}|{load2d.CACHE_VERSION}"
    key = os.path.join(SHARED_CACHE, hashlib.sha1(tag.encode()).hexdigest()[:16] + ".npz")
    return load2d.load_model(d, SHARED_CACHE if os.path.isfile(key) else PRIVATE_CACHE)


def fnum(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return fnum(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dump(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(jsonable(obj), f, indent=1)


def trimmed_mean(x, frac):
    """Symmetric trimmed mean: drop floor(frac n) values from each end."""
    x = np.sort(np.asarray(x, float))
    k = int(math.floor(frac * len(x)))
    return float(x[k:len(x) - k].mean()) if len(x) - 2 * k > 0 else float("nan")


def winsorised_mean(x, frac):
    """Symmetric winsorised mean: the floor(frac n) extreme values on each side set to the nearest kept value."""
    x = np.sort(np.asarray(x, float))
    k = int(math.floor(frac * len(x)))
    if k == 0:
        return float(x.mean())
    y = x.copy()
    y[:k] = x[k]
    y[len(x) - k:] = x[len(x) - k - 1]
    return float(y.mean())


def skewness(x):
    x = np.asarray(x, float)
    s = x.std()
    return float(((x - x.mean()) ** 3).mean() / s ** 3) if s > 0 else float("nan")


def describe(x):
    x = np.asarray(x, float)
    p = np.percentile(x, [1, 5, 10, 25, 50, 75, 90, 95, 99]) if len(x) else [float("nan")] * 9
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), sd=float(x.std(ddof=1)) if len(x) > 1 else None,
                skew=skewness(x), frac_zero=float((x == 0).mean()), frac_pos=float((x > 0).mean()), frac_neg=float((x < 0).mean()),
                min=float(x.min()), max=float(x.max()),
                p01=p[0], p05=p[1], p10=p[2], p25=p[3], p50=p[4], p75=p[5], p90=p[6], p95=p[7], p99=p[8],
                trim05=trimmed_mean(x, 0.05), trim10=trimmed_mean(x, 0.10), trim25=trimmed_mean(x, 0.25),
                wins05=winsorised_mean(x, 0.05), wins10=winsorised_mean(x, 0.10))


def paired_t(v):
    """Ten-seed style one-sample t test of mean = 0 (two-sided)."""
    from v51lib import estimators as es
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], float)
    n = len(v)
    if n < 3:
        return dict(n=n)
    m, sd = float(v.mean()), float(v.std(ddof=1))
    se = sd / math.sqrt(n)
    t = m / se if se > 0 else None
    return dict(n=n, mean=m, sd=sd, sem=se, t=t, p_t=es.t_two_sided_p(t, n - 1) if t is not None else None)


def pava(y, w):
    """Weighted pool-adjacent-violators (non-decreasing); identical algorithm to v4lib.stats.pava."""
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

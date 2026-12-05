#!/usr/bin/env python
r"""Round 5, referee R4 M3.2 (review v5.2c): attrition (selection) bounds at 128^3/L20 and bounds on
the mean shift exp<ln r>, alongside the existing median bounds (Section 5.4; e4_selection.csv from
analysis/v51/extras_v51.py block 'select', which covers 2D seed 1 at 6144^2 and 3D 256^3/L40 only).

Population (as block_select): every CDM central with M_excl > 0 whose CDM FoF mass lies in the
window [max(1.06 M_hm, 160), 6.67 M_hm). Each is either paired (its heaviest tracer-matched WDM FoF
group with a bound central, M_excl > 0 in both) or unpaired (fraction q). For a paired object
  ln r = ln(M_excl/M_FoF)_WDM - ln(M_excl/M_FoF)_CDM.
For an unpaired object ln r is undefined/unobserved; the bounds ask what the population statistic
could be for ANY value the unpaired objects might have had.

Bounds (all on ln r; tables report exp of them):
  median, worst case (Manski 1989/2003)   missing placed at -inf / +inf: [Q_obs((0.5-q)/(1-q)), Q_obs(0.5/(1-q))];
                                          unbounded (None) when q >= 0.5.  Reproduces e4_selection.csv.
  median, physical cap                    the WDM partner cannot have M_excl > M_FoF, so for an unpaired CDM
                                          central i, ln r_i <= U_i = -ln(M_excl/M_FoF)_CDM,i. Upper bound =
                                          median of {observed} U {U_i}; lower bound unchanged (no physical floor:
                                          (M_excl/M_FoF)_WDM can be arbitrarily small).
  mean, physical cap (upper only)         mean with missing at U_i. The worst-case LOWER bound of the mean is
                                          -inf (unbounded support), so no assumption-free two-sided mean bound exists.
  mean, empirical support p               (finite-interval sensitivity bounds, as suggested by the referee): missing
                                          values restricted to the observed range [Q_obs(p), min(U_i, Q_obs(1-p))],
                                          p = 0 (observed min/max), 0.01, 0.05. Lower: all missing at Q_obs(p);
                                          upper: all missing at min(U_i, Q_obs(1-p)). This assumes only that the
                                          unpaired objects are not more extreme than the p-tails of the paired ones.
  reference points                        MAR (= observed mean/median) and 'null' (missing at ln r = 0).
Sampling error of the bound end points: block bootstrap over the 4^3 (3D) / 10x10 (2D) patches of the CDM
central (population objects, paired or not, move with their patch); for the pooled 128^3 row, hierarchical
(seeds with replacement, then patches within seed), 1000 replicates, numpy default_rng(20261130 + key).
Reported: 16th percentile of each lower end point and 84th of each upper end point (outer 68 per cent
confidence set for the identified interval, Imbens & Manski 2004 style without the shrinkage refinement).

Variants: 'native' (excl/FoF at the finder's n_min = 20) everywhere; in 3D also 'depth15' (satellites
with < M_hm/15 particles added back to both members, Section 5.2 / 6.2 fixed depth; the cap uses the
add-back exclusive mass of the CDM central).

    python m32_manski_bounds.py [--n-boot 1000] [--skip-2d]
-> C:\cosmo-runs\analysis_v52\round5\m32_manski_bounds.json, m32_manski_bounds.csv
"""
import argparse, csv, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r5common as R  # noqa: E402
import numpy as np  # noqa: E402
from v51lib import d2, d3, estimators as es  # noqa: E402
from v3dlib import io as io3  # noqa: E402
import run_v51 as RV  # noqa: E402

PS = (0.0, 0.01, 0.05)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def population(C_nfof, C_excl, W_nfof, W_excl, iw, ic, units_c, mhm, cfg, depth=None, sat=None):
    """Per CDM central of the window population: (lr or nan, cap U, unit, paired flag). depth: N_hm/thr (add-back)."""
    if depth is not None:
        thr = mhm / depth
        C_excl = es.excl_with_threshold(C_excl, sat[0][0], sat[0][1], np.full(len(C_excl), thr))
        W_excl = es.excl_with_threshold(W_excl, sat[1][0], sat[1][1], np.full(len(W_excl), thr))
    lo_edge, hi_edge = max(cfg.window[0] * mhm, cfg.m_complete), cfg.window[1] * mhm
    pop = np.flatnonzero((C_excl > 0) & (C_nfof >= lo_edge) & (C_nfof < hi_edge))
    o = np.lexsort((-W_nfof[iw], ic))
    first = np.r_[True, ic[o][1:] != ic[o][:-1]]
    iw1, ic1 = iw[o][first], ic[o][first]
    m = np.isin(ic1, pop)
    a, b = iw1[m], ic1[m]
    lr_obs = np.log(W_excl[a] / C_excl[b]) - np.log(W_nfof[a] / C_nfof[b])
    pos = np.searchsorted(pop, b)
    lr = np.full(len(pop), np.nan)
    lr[pos] = lr_obs
    U = -np.log(C_excl[pop] / C_nfof[pop])
    fW = W_excl[a] / W_nfof[a]
    return dict(lr=lr, U=U, unit=units_c[pop], fW_max=float(fW.max()) if len(fW) else None, fC_max=float((C_excl[pop] / C_nfof[pop]).max()))


def bounds(lr, U):
    """All bounds (ln units) for one population; lr NaN = unpaired."""
    obs = np.isfinite(lr)
    x = np.sort(lr[obs])
    n, nobs = len(lr), int(obs.sum())
    q = 1 - nobs / n
    Um = U[~obs]
    out = dict(n_pop=n, n_pairs=nobs, q=q, mean_obs=float(x.mean()), median_obs=float(np.median(x)))
    if q < 0.5:
        out["median_manski"] = (float(np.quantile(x, (0.5 - q) / (1 - q))), float(np.quantile(x, 0.5 / (1 - q))))
    else:
        out["median_manski"] = (None, None)
    hi_cap = float(np.median(np.concatenate([x, Um])))
    out["median_cap"] = (out["median_manski"][0], min(hi_cap, out["median_manski"][1]) if out["median_manski"][1] is not None else hi_cap)
    out["mean_cap_upper"] = float((x.sum() + Um.sum()) / n)
    for p in PS:
        lo_v = float(np.quantile(x, p))
        hi_v = np.minimum(Um, float(np.quantile(x, 1 - p)))
        out[f"mean_emp_p{p:g}"] = (float((x.sum() + lo_v * len(Um)) / n), float((x.sum() + hi_v.sum()) / n))
    out["mean_null"] = float(x.sum() / n)
    out["median_null"] = float(np.median(np.concatenate([x, np.zeros(len(Um))])))
    return out


ENDS = [("median_manski", 0), ("median_manski", 1), ("median_cap", 1), ("mean_cap_upper", None)] + \
       [(f"mean_emp_p{p:g}", j) for p in PS for j in (0, 1)]


def endpoint(b, key, j):
    v = b[key]
    return v if j is None else v[j]


def boot(groups, n_boot, seed):
    """groups: list of population dicts (one per seed/box). Hierarchical bootstrap over groups then units."""
    rng = np.random.default_rng(seed)
    pre = []
    for g in groups:
        uu, inv = np.unique(g["unit"], return_inverse=True)
        idx = [np.flatnonzero(inv == k) for k in range(len(uu))]
        pre.append(idx)
    res = {f"{k}|{j}": [] for k, j in ENDS}
    for _ in range(n_boot):
        gpick = rng.integers(0, len(groups), len(groups)) if len(groups) > 1 else [0]
        lr, U = [], []
        for gi in gpick:
            idx = pre[gi]
            pick = rng.integers(0, len(idx), len(idx))
            sel = np.concatenate([idx[k] for k in pick])
            lr.append(groups[gi]["lr"][sel]); U.append(groups[gi]["U"][sel])
        lr, U = np.concatenate(lr), np.concatenate(U)
        if np.isfinite(lr).sum() < 10:
            continue
        b = bounds(lr, U)
        for k, j in ENDS:
            v = endpoint(b, k, j)
            res[f"{k}|{j}"].append(np.nan if v is None else v)
    out = {}
    for kk, v in res.items():
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        out[kk] = dict(p16=float(np.percentile(v[ok], 16)) if ok.sum() > 10 else None, p84=float(np.percentile(v[ok], 84)) if ok.sum() > 10 else None,
                       frac_finite=float(ok.mean()) if len(v) else 0.0)
    return out


def ex(v):
    return None if v is None else math.exp(v)


def row(label, mhm, var, b, bs):
    def ci(k, j, side):
        x = bs.get(f"{k}|{j}", {})
        return ex(x.get("p16" if side == "lo" else "p84"))
    mm, mc = b["median_manski"], b["median_cap"]
    r = [label, mhm, var, b["n_pop"], b["n_pairs"], b["q"], ex(b["median_obs"]), ex(b["mean_obs"]),
         ex(mm[0]), ex(mm[1]), ex(mc[1]),
         ci("median_manski", 0, "lo") if mm[0] is not None else None, ci("median_manski", 1, "hi") if mm[1] is not None else None,
         ci("median_cap", 1, "hi"),
         ex(b["mean_cap_upper"]), ci("mean_cap_upper", None, "hi")]
    for p in PS:
        lo, hi = b[f"mean_emp_p{p:g}"]
        r += [ex(lo), ex(hi), ci(f"mean_emp_p{p:g}", 0, "lo"), ci(f"mean_emp_p{p:g}", 1, "hi")]
    r += [ex(b["median_null"]), ex(b["mean_null"])]
    return r


HEAD = ["suite", "M_hm", "variant", "n_cdm_population", "n_pairs", "frac_unpaired", "median_obs", "gmean_obs",
        "median_manski_lo", "median_manski_hi", "median_cap_hi", "median_manski_lo_p16", "median_manski_hi_p84", "median_cap_hi_p84",
        "gmean_cap_hi", "gmean_cap_hi_p84"] + \
       [f"gmean_emp_p{p:g}_{s}" for p in PS for s in ("lo", "hi", "lo_p16", "hi_p84")] + ["median_null_missing_at_1", "gmean_null_missing_at_1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--skip-2d", action="store_true")
    ap.add_argument("--root3d", default=os.path.join(R.RUNS, "exp-3d"))
    a = ap.parse_args()
    os.makedirs(R.OUT, exist_ok=True)
    cfg3, cfg2 = d3.Cfg(), d2.Cfg()
    J = dict(meta=dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), script="analysis/v52/round5/m32_manski_bounds.py", n_boot=a.n_boot,
                       note="ln-space bounds; exp() in CSV. None = unbounded."), rows={})
    rows = []
    pools = {}
    for key, runs in sorted(RV.discover_3d(a.root3d).items()):
        seed, n_side, box, binv = key
        if binv != "v5" or not ((n_side == 128 and abs(box - 20) < 1e-6) or (n_side == 256 and abs(box - 40) < 1e-6)):
            continue
        label = f"seed{seed}_n{n_side}_L{box:g}"
        cd = [r for r in runs if r[2] == 0][0]
        C = io3.load(cd[1], cd[0])
        for wname, wf, mhm in sorted((r for r in runs if r[2] > 0), key=lambda r: r[2]):
            W = io3.load(wf, wname)
            P = d3.prepare(C, W, cfg3)
            for var, dep in (("native", None), ("depth15", 15.0)):
                g = population(C.h_nfof, C.h_excl, W.h_nfof, W.h_excl, P["iw"], P["ic"], P["patch_c"], mhm, cfg3, dep, (P["sat_c"], P["sat_w"]))
                b = bounds(g["lr"], g["U"])
                bs = boot([g], a.n_boot, 20261130 + seed * 1000 + int(mhm) + (7 if dep else 0))
                J["rows"][f"{label}|{mhm:g}|{var}"] = dict(bounds=b, boot=bs, fW_max_observed=g["fW_max"], fC_max=g["fC_max"])
                rows.append(row(label, mhm, var, b, bs))
                if n_side == 128:
                    pools.setdefault((mhm, var), []).append(g)
                log(label, mhm, var, "q=%.3f" % b["q"], "median_manski", [ex(v) for v in b["median_manski"]], "mean_cap_hi %.4f" % ex(b["mean_cap_upper"]))
            del W, P
        del C
    for (mhm, var), gs in sorted(pools.items()):
        lr = np.concatenate([g["lr"] for g in gs]); U = np.concatenate([g["U"] for g in gs])
        b = bounds(lr, U)
        bs = boot(gs, a.n_boot, 20261130 + 99000 + int(mhm) + (7 if var == "depth15" else 0))
        J["rows"][f"128^3/L20 seeds 42-46 pooled|{mhm:g}|{var}"] = dict(bounds=b, boot=bs, n_seeds=len(gs))
        rows.append(row("128^3/L20 seeds 42-46 pooled", mhm, var, b, bs))
        log("pooled 128", mhm, var, "q=%.3f" % b["q"], [ex(v) for v in b["median_manski"]])
    if not a.skip_2d:
        cdm, wdm = RV.models_2d(r"D:\cosmo-runs\experiments\exp-v4")
        C = R.load2d_model(cdm)
        for mhm, wd in wdm.items():
            if mhm not in (300.0, 1000.0, 3000.0):
                continue
            W = R.load2d_model(wd)
            P = d2.prepare(C, W, cfg2)
            g = population(C.h_nfof, C.h_mcen, W.h_nfof, W.h_mcen, P["iw"], P["ic"], P["patch_c"], mhm, cfg2)
            b = bounds(g["lr"], g["U"])
            bs = boot([g], a.n_boot, 20261130 + 2000000 + int(mhm))
            J["rows"][f"2D seed1_6144|{mhm:g}|native"] = dict(bounds=b, boot=bs, fW_max_observed=g["fW_max"], fC_max=g["fC_max"])
            rows.append(row("2D seed1_6144", mhm, "native", b, bs))
            log("2D", mhm, "q=%.3f" % b["q"], [ex(v) for v in b["median_manski"]], "mean_cap_hi %.4f" % ex(b["mean_cap_upper"]))
            del W, P
    with open(os.path.join(R.OUT, "m32_manski_bounds.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        for r in rows:
            w.writerow(["" if v is None else (f"{v:.6g}" if isinstance(v, float) else v) for v in r])
    R.dump(os.path.join(R.OUT, "m32_manski_bounds.json"), J)
    log("written")


if __name__ == "__main__":
    main()

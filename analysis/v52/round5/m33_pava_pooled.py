#!/usr/bin/env python
r"""Round 5, referee R4 M3.3 (review v5.2c): Section 7.2 half-suppression mass at 128^3/L20.

The paper quotes the five-seed arithmetic mean +- sd of per-seed isotonic (PAVA) M50/M_hm
(cleaned FoF, M_hm = 3000: 1.63 +- 1.10, driven by seed 43 = 3.577 against 0.97-1.33), from
analysis/v52/suppression_clean.py --part 3d (supp3d_seed_scatter.csv). The referee asks for
  (a) the 5-seed POOLED curve's M50 (counts summed over seeds, one PAVA fit), with an error;
  (b) the cross-seed median + IQR of the per-seed M50;
  (c) or a continuous interpolation instead of the 0.15-dex step crossing.
This script recomputes, from the catalogues, exactly the suppression_clean.py curves (same x grid,
completeness cut, 4^3 patches, cleaning variants 'none' and 'L14_wdm', per-seed patch bootstrap with
the same stream 'patch3|4' so that per-seed values and publishability reproduce supp3d_quantiles.csv),
and adds:
  pooled      sum of the five seeds' counts per bin, PAVA (weights n_CDM), linear crossing in ln x
              (identical estimator to the per-seed one); error from a hierarchical bootstrap
              (seeds with replacement, then the 64 patches within each drawn seed), 1000 replicates,
              numpy default_rng(20261130).
  cir         centred isotonic regression (Oron & Flournoy 2017): each PAVA block is placed at the
              n_CDM-weighted mean ln x of its bins and the crossing is interpolated linearly between
              block centres, which removes the plateau-length jumps of the step crossing; per seed and pooled.
  grid shift  the same quantities with the 0.15-dex bin edges shifted by +0.05 and +0.10 dex
              (quantisation sensitivity of the point values).
  seed stats  per-seed M50 (publishable only, as the paper), their mean +- sd, median, IQR
              (numpy linear percentiles 25/75 of the five values), min-max.
  band        pointwise 16-84 and 25-75 per cent hierarchical-bootstrap band of the pooled PAVA curve.
Outputs: C:\cosmo-runs\analysis_v52\round5\m33_pava_pooled.json, m33_pava_pooled.csv, m33_pava_pooled.png

    python m33_pava_pooled.py [--n-boot 1000]
"""
import argparse, csv, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r5common as R  # noqa: E402
import numpy as np  # noqa: E402
from v3dlib import io as io3, core as c3  # noqa: E402
from v4lib import stats as st  # noqa: E402
from v4lib.core import xgrid, unit_hist  # noqa: E402
from v51lib import estimators as es  # noqa: E402
import extras_v51 as EX  # noqa: E402
import run_v51 as RV  # noqa: E402

S_CUT, MLIM_FAC = 0.16, 0.5
LEVELS = (0.2, 0.5, 0.8)
SHIFTS = (0.0, 0.05, 0.10)
DEFS = ("fof", "excl", "m200c", "incl")
VARIANTS = ("none", "L14_wdm")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cir_crossing(lx, r, w, level):
    """Centred isotonic regression crossing: PAVA blocks at their weighted-mean ln x, linear in between."""
    f = R.pava(r, w)
    # blocks = runs of equal fitted value
    bx, by = [], []
    i = 0
    while i < len(f):
        j = i
        while j + 1 < len(f) and abs(f[j + 1] - f[i]) < 1e-12:
            j += 1
        ww = w[i:j + 1]
        bx.append(float((lx[i:j + 1] * ww).sum() / ww.sum()) if ww.sum() > 0 else float(lx[i:j + 1].mean()))
        by.append(float(f[i]))
        i = j + 1
    bx, by = np.array(bx), np.array(by)
    if by[0] >= level:
        return float("nan"), "below"
    for k in range(len(by) - 1):
        if by[k] < level <= by[k + 1]:
            t = (level - by[k]) / (by[k + 1] - by[k])
            return float(bx[k] + t * (bx[k + 1] - bx[k])), "ok"
    return float("nan"), "above"


def quantiles(xc, c, wv, mode):
    """M_q/M_hm for LEVELS from binned counts; mode 'step' (paper estimator) or 'cir'."""
    c = np.asarray(c, float); wv = np.asarray(wv, float)
    ok = c > 0
    if ok.sum() < 2:
        return [float("nan")] * len(LEVELS), ["empty"] * len(LEVELS)
    if mode == "step":
        return st.quantiles_from_counts(xc, c, wv, LEVELS)
    r = wv[ok] / c[ok]
    lx = np.log(np.asarray(xc, float)[ok])
    q, s = [], []
    for lev in LEVELS:
        v, ss = cir_crossing(lx, r, c[ok], lev)
        q.append(math.exp(v) if ss == "ok" else float("nan")); s.append(ss)
    return q, s


def pava_curve(xc, c, wv):
    c = np.asarray(c, float); wv = np.asarray(wv, float)
    out = np.full(len(c), np.nan)
    ok = c > 0
    if ok.sum() >= 1:
        out[ok] = R.pava(wv[ok] / c[ok], c[ok])
    return out


def summarize(best, boots, status):
    return st.summarize(best, boots, status)


def seed_data(root):
    """Per seed / M_hm / variant / def / shift: per-patch CDM and WDM counts on the valid bins."""
    cfg = c3.Config()
    P = cfg.npatch
    patch = lambda M: (np.floor(M.h_pos / M.box * P).astype(np.int64) % P) @ np.array([1, P, P * P])
    D = {}
    for key, runs in sorted(RV.discover_3d(root).items()):
        seed, n_side, box, binv = key
        if binv != "v5" or n_side != 128 or abs(box - 20) > 1e-6:
            continue
        cdm = [r for r in runs if r[2] == 0]
        if len(cdm) != 1:
            continue
        log("load seed", seed)
        C = io3.load(cdm[0][1], cdm[0][0])
        pc = patch(C)
        for wname, wf, mhm in sorted((r for r in runs if r[2] > 0), key=lambda r: r[2]):
            W = io3.load(wf, wname)
            scW, gcW = W.maps()
            sW_sub, _ = EX.lagrangian_sphericity(scW, W.n_side, len(W.s_n))
            sW_grp, _ = EX.lagrangian_sphericity(gcW, W.n_side, len(W.h_nfof))
            del scW, gcW
            mlim = EX.mlim_of(W)
            pw = patch(W)
            cenW = W.h_central
            brc = np.where(cenW >= 0, W.s_branch[np.maximum(cenW, 0)], -1)
            mpk_cenW = np.where(brc >= 0, W.b_mpeak[np.maximum(brc, 0)], np.where(cenW >= 0, W.s_n[np.maximum(cenW, 0)], np.nan))
            shapeGW = ~(sW_grp >= S_CUT)
            massGW = (cenW >= 0) & (mpk_cenW < MLIM_FAC * mlim)
            kW = ~W.s_cen & (W.s_gid >= 0)
            brW = W.s_branch[kW]
            mpkW = np.where(brW >= 0, W.b_mpeak[np.maximum(brW, 0)], W.s_n[kW])
            satflW = ~(sW_sub[kW] >= S_CUT) | (mpkW < MLIM_FAC * mlim)
            addW = lambda fl: np.bincount(W.s_gid[kW][fl], weights=W.s_n[kW][fl], minlength=len(W.h_nfof))
            var = {"none": (np.zeros(len(W.h_nfof), bool), np.zeros(kW.sum(), bool)), "L14_wdm": (shapeGW | massGW, satflW)}
            for vn, (dropW, sfW) in var.items():
                exW = np.where(W.h_excl > 0, W.h_excl + addW(sfW), W.h_excl)
                md = {"fof": (C.h_nfof, W.h_nfof), "excl": (C.h_excl, exW), "m200c": (C.h_m200c, W.h_m200c), "incl": (C.h_incl, W.h_incl)}
                for d, (mc, mw) in md.items():
                    kc, kw = mc > 0, ~dropW & (mw > 0)
                    for sh in SHIFTS:
                        edges = xgrid(cfg) * 10 ** sh
                        valid = edges[:-1] * mhm >= cfg.m_complete * (1 - 1e-9)
                        xc = np.sqrt(edges[:-1] * edges[1:])[valid]
                        cu = unit_hist(mc[kc] / mhm, pc[kc], P ** 3, edges)[:, valid]
                        wu = unit_hist(mw[kw] / mhm, pw[kw], P ** 3, edges)[:, valid]
                        D[(seed, mhm, vn, d, sh)] = (xc, cu, wu)
            log("  ", seed, mhm, "M_lim/M_hm %.3f" % (mlim / mhm))
            del W
        del C
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--root3d", default=os.path.join(R.RUNS, "exp-3d"))
    a = ap.parse_args()
    os.makedirs(R.OUT, exist_ok=True)
    cfg = c3.Config()
    D = seed_data(a.root3d)
    seeds = sorted({k[0] for k in D})
    mhms = sorted({k[1] for k in D})
    wts = st.boot_weights(st.rng_for(cfg.seed, f"patch3|{cfg.npatch}"), cfg.npatch ** 3, cfg.n_boot)   # paper's per-seed stream
    # hierarchical draws, shared by every (M_hm, variant, def, shift): seed picks and patch multiplicities
    rng = np.random.default_rng(20261130)
    nP = cfg.npatch ** 3
    picks = rng.integers(0, len(seeds), size=(a.n_boot, len(seeds)))
    pw = np.zeros((a.n_boot, len(seeds), nP))
    for b in range(a.n_boot):
        for j in range(len(seeds)):
            pw[b, j] = np.bincount(rng.integers(0, nP, nP), minlength=nP)
    ref = {}
    refp = os.path.join(R.RUNS, "analysis_v52", "suppression", "supp3d_quantiles.csv")
    if os.path.isfile(refp):
        for r in csv.DictReader(open(refp, encoding="utf-8")):
            if r["level"] == "M50" and "_n128_L20_" in r["suite"]:
                ref[(int(r["suite"][4:6]), float(r["M_hm"]), r["variant"], r["definition"])] = (R.fnum(r["M_over_Mhm"]) if r["M_over_Mhm"] else None, r["publishable"] == "True")
    J = dict(meta=dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), script="analysis/v52/round5/m33_pava_pooled.py", n_boot=a.n_boot, seeds=seeds,
                       per_seed_bootstrap="4^3 patch bootstrap, stream patch3|4, 1000 replicates (as suppression_clean.py)",
                       pooled_bootstrap="hierarchical: seeds with replacement, then 64 patches within each drawn seed; default_rng(20261130)",
                       iqr="numpy linear-interpolation percentiles 25 and 75 of the publishable per-seed values"), rows={})
    rows = []
    for mhm in mhms:
        for vn in VARIANTS:
            for d in DEFS:
                for sh in SHIFTS:
                    xc = D[(seeds[0], mhm, vn, d, sh)][0]
                    E = dict(per_seed={})
                    for mode in ("step", "cir"):
                        # per seed, paper's estimator and gate
                        vals = {}
                        for s in seeds:
                            _, cu, wu = D[(s, mhm, vn, d, sh)]
                            q0, s0 = quantiles(xc, cu.sum(0), wu.sum(0), mode)
                            cb, wb = wts @ cu, wts @ wu
                            qb = np.array([quantiles(xc, cb[i], wb[i], mode)[0][1] for i in range(len(wts))])
                            sm = summarize(q0[1], qb, s0[1])
                            pub, why = es.gate_quantile(sm)
                            E["per_seed"].setdefault(s, {})[mode] = dict(sm, publishable=pub, reason=why,
                                                                         ref_supp3d=ref.get((s, mhm, vn, d)) if (mode == "step" and sh == 0) else None)
                            if pub:
                                vals[s] = sm["best"]
                        v = np.array(list(vals.values()), float)
                        E[f"seed_stats_{mode}"] = dict(n_publishable=len(v), values=vals,
                                                       mean=float(v.mean()) if len(v) else None, sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                                                       median=float(np.median(v)) if len(v) else None,
                                                       q25=float(np.percentile(v, 25)) if len(v) else None, q75=float(np.percentile(v, 75)) if len(v) else None,
                                                       min=float(v.min()) if len(v) else None, max=float(v.max()) if len(v) else None,
                                                       median_ln_mean=float(math.exp(np.log(v).mean())) if len(v) else None)
                        # pooled
                        C0 = sum(D[(s, mhm, vn, d, sh)][1].sum(0) for s in seeds)
                        W0 = sum(D[(s, mhm, vn, d, sh)][2].sum(0) for s in seeds)
                        q0, s0 = quantiles(xc, C0, W0, mode)
                        qb = np.full((a.n_boot, len(LEVELS)), np.nan)
                        curves = np.full((a.n_boot, len(xc)), np.nan) if mode == "step" else None
                        for b in range(a.n_boot):
                            cbs = np.zeros(len(xc)); wbs = np.zeros(len(xc))
                            for j, si in enumerate(picks[b]):
                                _, cu, wu = D[(seeds[si], mhm, vn, d, sh)]
                                cbs += pw[b, j] @ cu; wbs += pw[b, j] @ wu
                            qb[b] = quantiles(xc, cbs, wbs, mode)[0]
                            if curves is not None:
                                curves[b] = pava_curve(xc, cbs, wbs)
                        pooled = {f"M{int(round(lev * 100))}": dict(summarize(q0[k], qb[:, k], s0[k])) for k, lev in enumerate(LEVELS)}
                        for k in pooled:
                            pooled[k]["publishable"], pooled[k]["reason"] = es.gate_quantile(pooled[k])
                            bb = qb[:, LEVELS.index(int(k[1:]) / 100)]
                            bb = bb[np.isfinite(bb)]
                            pooled[k]["q25"], pooled[k]["q75"] = (float(np.percentile(bb, 25)), float(np.percentile(bb, 75))) if len(bb) >= 10 else (None, None)
                        E[f"pooled_{mode}"] = pooled
                        if curves is not None:
                            with np.errstate(all="ignore"):
                                E["pooled_curve"] = dict(x=xc, n_cdm=C0, n_wdm=W0, ratio=np.where(C0 > 0, W0 / np.maximum(C0, 1e-300), np.nan),
                                                         pava=pava_curve(xc, C0, W0),
                                                         band16=np.nanpercentile(curves, 16, 0), band84=np.nanpercentile(curves, 84, 0),
                                                         band25=np.nanpercentile(curves, 25, 0), band75=np.nanpercentile(curves, 75, 0),
                                                         per_seed_pava={s: pava_curve(xc, D[(s, mhm, vn, d, sh)][1].sum(0), D[(s, mhm, vn, d, sh)][2].sum(0)) for s in seeds})
                        p = pooled["M50"]
                        ss = E[f"seed_stats_{mode}"]
                        rows.append([mhm, vn, d, sh, mode, ss["n_publishable"], ss["mean"], ss["sd"], ss["median"], ss["q25"], ss["q75"], ss["min"], ss["max"],
                                     ";".join(f"s{k}={x:.3f}" for k, x in ss["values"].items()),
                                     p.get("best"), p.get("lo"), p.get("hi"), p.get("q25"), p.get("q75"), p.get("lo95"), p.get("hi95"), p.get("frac_bracketed"), p["publishable"]])
                    J["rows"][f"{mhm:g}|{vn}|{d}|{sh:g}"] = E
                    st_ = E["seed_stats_step"]; ps = E["pooled_step"]["M50"]; pc_ = E["pooled_cir"]["M50"]
                    log(f"{mhm:g} {vn} {d} shift {sh:g}: seeds {st_['values']} | pooled step {ps.get('best')} [{ps.get('lo')},{ps.get('hi')}] | pooled cir {pc_.get('best')}")
    head = ["M_hm", "variant", "definition", "grid_shift_dex", "crossing", "n_seeds_publishable", "seed_mean", "seed_sd", "seed_median", "seed_q25", "seed_q75",
            "seed_min", "seed_max", "per_seed", "pooled_M50", "pooled_p16", "pooled_p84", "pooled_p25", "pooled_p75", "pooled_p2.5", "pooled_p97.5",
            "pooled_frac_bracketed", "pooled_publishable"]
    with open(os.path.join(R.OUT, "m33_pava_pooled.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        for r in rows:
            w.writerow(["" if v is None else (f"{v:.6g}" if isinstance(v, float) else v) for v in r])
    R.dump(os.path.join(R.OUT, "m33_pava_pooled.json"), J)
    # figure: cleaned (L14_wdm) FoF, shift 0
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, len(mhms), figsize=(5 * len(mhms), 4), sharey=True)
        for i, mhm in enumerate(mhms):
            E = J["rows"][f"{mhm:g}|L14_wdm|fof|0"]
            pcv = E["pooled_curve"]
            x = np.asarray(pcv["x"])
            for s, y in pcv["per_seed_pava"].items():
                ax[i].plot(x, y, color="0.7", lw=0.8, drawstyle="steps-mid")
            ax[i].fill_between(x, pcv["band16"], pcv["band84"], color="#1f77b4", alpha=0.2, step="mid", label="pooled 16-84 (hier. boot)")
            ax[i].fill_between(x, pcv["band25"], pcv["band75"], color="#1f77b4", alpha=0.35, step="mid", label="pooled 25-75")
            ax[i].plot(x, pcv["pava"], color="#1f77b4", lw=1.6, drawstyle="steps-mid", label="pooled PAVA")
            ax[i].plot(x, pcv["ratio"], "o", ms=3, color="#1f77b4")
            ax[i].axhline(0.5, color="k", lw=0.6, ls=":")
            m = E["pooled_step"]["M50"]
            if m.get("best"):
                ax[i].axvline(m["best"], color="#1f77b4", lw=0.8, ls="--")
            ax[i].set_xscale("log"); ax[i].set_xlim(0.1, 30); ax[i].set_ylim(0, 1.15)
            ax[i].set_title(f"128^3/L20 cleaned FoF, M_hm={mhm:g}"); ax[i].set_xlabel("M/M_hm")
        ax[0].set_ylabel("n_WDM / n_CDM"); ax[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(R.OUT, "m33_pava_pooled.png"), dpi=130)
    except Exception as ex:
        log("figure failed", ex)
    log("written")


if __name__ == "__main__":
    main()

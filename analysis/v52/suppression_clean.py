#!/usr/bin/env python
r"""Round-3 (v5.2b action items 5 and 6): suppression curves on cleaned catalogues and a
regularised universality test.  Read-only on every run directory and on the v5.1 caches.

    python -I suppression_clean.py --part 3d   [--out C:\cosmo-runs\analysis_v52\suppression]
    python -I suppression_clean.py --part 2d

Part 3d (item 5, referee R3)
  Field WDM/CDM count-ratio curves and isotonic M20/M50/M80 of every v5 3D suite, exactly as
  analysis/v3d/v3dlib/core.py (same x grid, completeness cut, 4^3 patch bootstrap with the same
  random stream 'patch3|4', same PAVA quantiles), but on catalogues cleaned with the paper's
  Section 3.5 rule (Lovell et al. 2014 as coded in analysis/v51/extras_v51.py block_sph):
    a group is spurious if the Lagrangian sphericity s = c/a of its a = 1 FoF particles is < 0.16,
    or the whole-branch exclusive M_peak of its bound central is < 0.5 M_lim (Wang & White 2007);
    spurious satellites (same two cuts on the subhalo) are returned to their central (exclusive mass).
  Variants: none (reproduces v3d_quantiles.csv), L14_wdm (rule on WDM only, as Lovell et al. 2014),
  L14_sym (shape cut also on CDM groups and satellites), mass_wdm (only the M_peak cut),
  L14cen_wdm (shape of the bound central subhalo instead of the FoF group; diagnostic).
  Also: flagged-group counts by mass bin for WDM and CDM (R3's claim).
  -> supp3d_quantiles.csv, supp3d_flag_counts.csv, supp3d_seed_scatter.csv, supp3d.json

Part 2d (item 6, referee R4)
  The Section 7.1 collapse / drift test of 2D seed 1 (6144^2), rebuilt from the per-patch counts
  (10 x 10 patches, the same 1000 replicate multiplicities 'patch|v5' as run_v51.py) with
    (a) the original estimator (bootstrap covariance, pseudo-inverse, Hartlap factor with n_boot)
        -- reproduces c5_universality.csv;
    (b) Hartlap factor with the number of independent units (100 patches) instead of n_boot;
    (c) delete-one-patch jackknife covariance with Ledoit-Wolf-type shrinkage of the correlation
        matrix towards the identity (Schaefer & Strimmer 2005 target D; intensity estimated from
        the jackknife pseudo-values);
    (d) the p-value of (c) calibrated by a bootstrap of the whole test: each replicate re-estimates
        the shrunk jackknife covariance on its own resampled patches and evaluates the collapse
        chi-square of the replicate centred on the data (null imposed); the GLS drift slope's
        bootstrap standard deviation (covariance re-estimated per replicate) is its honest error.
  -> univ2d.csv, univ2d.json
"""
import argparse, csv, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(AN, "v51"))
sys.path.insert(0, os.path.join(AN, "v3d"))
sys.path.insert(0, os.path.join(AN, "v4"))
import numpy as np  # noqa: E402

S_CUT = 0.16
MLIM_FAC = 0.5


RUNS = os.environ.get("COSMO_RUNS", r"C:\cosmo-runs")       # data root (archive layout); round 4: no hard-coded paths


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def wcsv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else (f"{v:.6g}" if isinstance(v, float) else v) for v in r])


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
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ============================================================================ part 3d
def part3d(out, root):
    from v3dlib import io as io3, core as c3, tf as tf3  # noqa: F401
    from v4lib import stats as st
    from v4lib.core import xgrid, unit_hist
    from v51lib import estimators as es
    import extras_v51 as EX
    import run_v51 as RV

    cfg = c3.Config()                      # n_boot 1000, seed 20261129, npatch 4, dex 0.15, m_complete 160 (as run_v3d.py)
    edges = xgrid(cfg)
    xc = np.sqrt(edges[:-1] * edges[1:])
    P = cfg.npatch
    wts = st.boot_weights(st.rng_for(cfg.seed, f"patch3|{P}"), P ** 3, cfg.n_boot)
    patch = lambda M: (np.floor(M.h_pos / M.box * P).astype(np.int64) % P) @ np.array([1, P, P * P])
    ref = {}
    with open(os.path.join(RUNS, "analysis_v51", "v3d_quantiles.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["sample"] == "field":
                ref[(r["suite"], float(r["M_hm"]), r["definition"], r["level"])] = fnum(r["M_over_Mhm"]) if r["M_over_Mhm"] else None
    qrows, frows, J = [], [], {"suites": {}}
    for key, runs in sorted(RV.discover_3d(root).items()):
        seed, n_side, box, binv = key
        if binv != "v5":
            continue
        cdm = [r for r in runs if r[2] == 0]
        if len(cdm) != 1:
            continue
        label = f"seed{seed}_n{n_side}_L{box:g}_v5"
        log("3d", label)
        C = io3.load(cdm[0][1], cdm[0][0])
        scC, gcC = C.maps()
        sC_sub, _ = EX.lagrangian_sphericity(scC, C.n_side, len(C.s_n))
        sC_grp, _ = EX.lagrangian_sphericity(gcC, C.n_side, len(C.h_nfof))
        del scC, gcC
        pc = patch(C)
        kC = ~C.s_cen & (C.s_gid >= 0)
        cenC = C.h_central
        sC_cen = np.where(cenC >= 0, sC_sub[np.maximum(cenC, 0)], np.nan)
        J["suites"][label] = {"models": {}}
        for wname, wf, mhm in sorted((r for r in runs if r[2] > 0), key=lambda r: r[2]):
            W = io3.load(wf, wname)
            scW, gcW = W.maps()
            sW_sub, _ = EX.lagrangian_sphericity(scW, W.n_side, len(W.s_n))
            sW_grp, _ = EX.lagrangian_sphericity(gcW, W.n_side, len(W.h_nfof))
            del scW, gcW
            mlim = EX.mlim_of(W)
            pw = patch(W)
            valid = edges[:-1] * mhm >= cfg.m_complete * (1 - 1e-9)
            # group flags
            cenW = W.h_central
            brc = np.where(cenW >= 0, W.s_branch[np.maximum(cenW, 0)], -1)
            mpk_cenW = np.where(brc >= 0, W.b_mpeak[np.maximum(brc, 0)], np.where(cenW >= 0, W.s_n[np.maximum(cenW, 0)], np.nan))
            shapeGW = ~(sW_grp >= S_CUT)
            massGW = (cenW >= 0) & (mpk_cenW < MLIM_FAC * mlim)           # groups without a bound central: shape cut only
            sW_cen = np.where(cenW >= 0, sW_sub[np.maximum(cenW, 0)], np.nan)
            shapeCenW = (cenW >= 0) & ~(sW_cen >= S_CUT)
            shapeGC = ~(sC_grp >= S_CUT)
            # satellite flags (as extras_v51.block_sph)
            kW = ~W.s_cen & (W.s_gid >= 0)
            brW = W.s_branch[kW]
            mpkW = np.where(brW >= 0, W.b_mpeak[np.maximum(brW, 0)], W.s_n[kW])
            satflW = ~(sW_sub[kW] >= S_CUT) | (mpkW < MLIM_FAC * mlim)
            satflW_mass = mpkW < MLIM_FAC * mlim
            satflC = ~(sC_sub[kC] >= S_CUT)
            addW = lambda fl: np.bincount(W.s_gid[kW][fl], weights=W.s_n[kW][fl], minlength=len(W.h_nfof))
            addC = lambda fl: np.bincount(C.s_gid[kC][fl], weights=C.s_n[kC][fl], minlength=len(C.h_nfof))
            noC = np.zeros(len(C.h_nfof), bool)
            variants = {
                "none": (np.zeros(len(W.h_nfof), bool), noC, np.zeros(kW.sum(), bool), np.zeros(kC.sum(), bool)),
                "L14_wdm": (shapeGW | massGW, noC, satflW, np.zeros(kC.sum(), bool)),
                "L14_sym": (shapeGW | massGW, shapeGC, satflW, satflC),
                "mass_wdm": (massGW, noC, satflW_mass, np.zeros(kC.sum(), bool)),
                "L14cen_wdm": (shapeCenW | massGW, noC, satflW, np.zeros(kC.sum(), bool)),
            }
            mj = J["suites"][label]["models"][f"{mhm:g}"] = dict(M_lim=mlim, M_lim_over_Mhm=mlim / mhm, variants={})
            for vn, (dropW, dropC, sfW, sfC) in variants.items():
                exW = np.where(W.h_excl > 0, W.h_excl + addW(sfW), W.h_excl)
                exC = np.where(C.h_excl > 0, C.h_excl + addC(sfC), C.h_excl)
                massdefs = {"fof": (C.h_nfof, W.h_nfof), "excl": (exC, exW), "m200c": (C.h_m200c, W.h_m200c), "incl": (C.h_incl, W.h_incl)}
                vj = mj["variants"][vn] = dict(n_wdm_groups_dropped_ge_complete=int((dropW & (W.h_nfof >= cfg.m_complete)).sum()),
                                               n_cdm_groups_dropped_ge_complete=int((dropC & (C.h_nfof >= cfg.m_complete)).sum()), curves={}, quantiles={})
                for d, (mc, mw) in massdefs.items():
                    kc, kw = ~dropC & (mc > 0), ~dropW & (mw > 0)
                    cu = unit_hist(mc[kc] / mhm, pc[kc], P ** 3, edges)[:, valid]
                    wu = unit_hist(mw[kw] / mhm, pw[kw], P ** 3, edges)[:, valid]
                    r0, e, _ = st.boot_ratio(cu, wu, wts)
                    q, _ = st.boot_quantiles(xc[valid], cu, wu, wts)
                    vj["curves"][d] = dict(x=xc[valid], n_cdm=cu.sum(0), n_wdm=wu.sum(0), ratio=r0, err=e)
                    for lev, s in q.items():
                        nm = f"M{int(round(lev * 100))}"
                        pub, why = es.gate_quantile(s)
                        vj["quantiles"].setdefault(d, {})[nm] = dict(s, publishable=pub, reason=why)
                        qrows.append([label, mhm, mlim, vn, d, nm, s.get("status"), s.get("best"), s.get("lo"), s.get("hi"), s.get("frac_bracketed"),
                                      pub, why, ref.get((label, mhm, d, nm)) if vn == "none" else None])
            # flag counts by mass bin (FoF mass of the group), WDM and CDM, and the window pairs
            for tag, M, sh, ms, scen in (("wdm", W, shapeGW, massGW, shapeCenW), ("cdm", C, shapeGC, np.zeros(len(C.h_nfof), bool),
                                                                               (C.h_central >= 0) & ~(sC_cen >= S_CUT))):
                nf = M.h_nfof
                bins = [("<M_lim", 0, mlim), ("M_lim-2M_lim", mlim, 2 * mlim), ("2-4 M_lim", 2 * mlim, 4 * mlim), ("4-8 M_lim", 4 * mlim, 8 * mlim),
                        ("8-16 M_lim", 8 * mlim, 16 * mlim), (">=16 M_lim", 16 * mlim, 1e15)]
                bins += [("x 0.5-1", 0.5 * mhm, mhm), ("x 1-2", mhm, 2 * mhm), ("x 2-4", 2 * mhm, 4 * mhm), ("x 4-10", 4 * mhm, 10 * mhm),
                         ("x >=10", 10 * mhm, 1e15), ("all >= m_complete(160)", cfg.m_complete, 1e15)]
                for bn, lo, hi in bins:
                    k = (nf >= lo) & (nf < hi) & (nf >= 20)
                    frows.append([label, mhm, mlim, tag, bn, int(k.sum()), int((k & sh).sum()), int((k & ms).sum()), int((k & (sh | ms)).sum()),
                                  int((k & scen).sum()), int((k & (M.h_central < 0)).sum())])
            # window pairs (paper's FoF-window central pairs): WDM group flagged by shape
            from v51lib import d3
            cfg3 = d3.Cfg()
            P0 = d3.prepare(C, W, cfg3)
            kwin = d3.window_mask(W.h_nfof[P0["iw"]], C.h_nfof[P0["ic"]], mhm, cfg3)
            a_w, b_c = P0["iw"][kwin], P0["ic"][kwin]
            mj["window_pairs"] = dict(n=int(len(a_w)), n_wdm_group_shape_flag=int(shapeGW[a_w].sum()), n_cdm_partner_group_shape_flag=int(shapeGC[b_c].sum()),
                                      n_both=int((shapeGW[a_w] & shapeGC[b_c]).sum()), n_wdm_central_sub_shape_flag=int(shapeCenW[a_w].sum()),
                                      wdm_flagged_fof_over_Mlim=sorted((W.h_nfof[a_w][shapeGW[a_w]] / mlim).round(2).tolist()),
                                      wdm_flagged_sphericity=sorted(sW_grp[a_w][shapeGW[a_w]].round(3).tolist()),
                                      cdm_partner_sphericity_of_wdm_flagged=(sC_grp[b_c][shapeGW[a_w]]).round(3).tolist())
            log("  ", label, mhm, "window", mj["window_pairs"]["n"], "wdm flagged", mj["window_pairs"]["n_wdm_group_shape_flag"],
                "cdm partner flagged", mj["window_pairs"]["n_cdm_partner_group_shape_flag"])
            del W, P0
        del C
    wcsv(os.path.join(out, "supp3d_quantiles.csv"), ["suite", "M_hm", "M_lim", "variant", "definition", "level", "status", "M_over_Mhm", "lo", "hi",
                                                     "frac_bracketed", "publishable", "gate_reason", "v51_reference_M_over_Mhm"], qrows)
    wcsv(os.path.join(out, "supp3d_flag_counts.csv"), ["suite", "M_hm", "M_lim", "run", "fof_mass_bin", "n_groups", "n_shape_flag_group_s_lt_0.16",
                                                       "n_mass_flag_Mpeak_lt_half_Mlim", "n_flag_L14", "n_shape_flag_central_subhalo", "n_without_bound_central"], frows)
    # 128^3 seed scatter of M50 (publishable values only), per variant and definition
    srows = []
    for vn in ("none", "L14_wdm", "L14_sym"):
        for d in ("fof", "excl", "m200c", "incl"):
            for mhm in (300.0, 1000.0, 3000.0):
                vals = {}
                for lab, s in J["suites"].items():
                    if "_n128_L20_" not in lab:
                        continue
                    q = s["models"].get(f"{mhm:g}", {}).get("variants", {}).get(vn, {}).get("quantiles", {}).get(d, {}).get("M50")
                    if q and q["publishable"]:
                        vals[lab] = q["best"]
                v = np.array(list(vals.values()))
                srows.append([vn, d, mhm, len(v), float(v.mean()) if len(v) else None, float(v.std(ddof=1)) if len(v) > 1 else None,
                              ";".join(f"{k.split('_')[0]}={x:.4g}" for k, x in vals.items())])
    wcsv(os.path.join(out, "supp3d_seed_scatter.csv"), ["variant", "definition", "M_hm", "n_seeds_publishable", "mean_M50_over_Mhm", "sd", "per_seed"], srows)
    J["meta"] = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), script="analysis/v52/suppression_clean.py --part 3d", s_cut=S_CUT, mlim_fac=MLIM_FAC,
                     bootstrap="4^3 sub-cube patch bootstrap, 1000 replicates, stream patch3|4 (identical to analysis/v3d run_v3d.py)",
                     group_rule="WDM FoF group dropped if Lagrangian sphericity of its a=1 FoF particles < 0.16 or whole-branch exclusive M_peak of its bound central < 0.5 M_lim; "
                                "spurious satellites (s_sub < 0.16 or M_peak < 0.5 M_lim) returned to the central's exclusive mass")
    with open(os.path.join(out, "supp3d.json"), "w", encoding="utf-8") as f:
        json.dump(jsonable(J), f, indent=1)
    log("written 3d")


# ============================================================================ part 2d
def ratio_from(cu, wu, w=None):
    """y = sum_w(W)/sum_w(C) per bin for multiplicities w (None = all ones)."""
    if w is None:
        c, x = cu.sum(0), wu.sum(0)
    else:
        c, x = w @ cu, w @ wu
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(c > 0, x / c, np.nan)


def jackknife_pseudo(cu, wu, w=None):
    """Delete-one-unit pseudo-values of the binned ratio. Units with multiplicity m > 1 appear m
    times (one deletion each); units with m = 0 do not appear. Returns (n_inst, n_bins)."""
    n = cu.shape[0]
    w = np.ones(n) if w is None else np.asarray(w, float)
    c, x = w @ cu, w @ wu
    inst = np.repeat(np.arange(n), w.astype(int))
    with np.errstate(divide="ignore", invalid="ignore"):
        yd = (x[None, :] - wu[inst]) / (c[None, :] - cu[inst])
    return yd


def jackknife_pseudo_distinct(cu, wu, w):
    """Round 4 (referee R4): delete-one-DISTINCT-unit pseudo-values inside a bootstrap replicate: every copy
    of a resampled unit is deleted together, so duplicated patches count once (n = number of distinct units).
    Sensitivity check only, and NOT a valid calibration: the observed statistic uses the ordinary 100-unit
    jackknife, so replicates must apply the same estimator to the resampled data (copies as separate draws).
    Mixing estimators over-estimates the replicate covariance: its null mean of T is about half the dof."""
    w = np.asarray(w, float)
    c, x = w @ cu, w @ wu
    keep = np.where(w > 0)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        return (x[None, :] - w[keep, None] * wu[keep]) / (c[None, :] - w[keep, None] * cu[keep])


def jk_cov(yd):
    n = yd.shape[0]
    m = yd.mean(0)
    d = yd - m
    return (n - 1) / n * (d.T @ d), n


def shrink_corr(yd):
    """Jackknife covariance with Ledoit-Wolf-type shrinkage of the correlation matrix towards the
    identity (Schaefer & Strimmer 2005, target D: variances kept, correlations shrunk by lambda).
    The jackknife 'samples' are the scaled pseudo-values sqrt(n-1) (y_(-i) - mean), whose plain
    sample covariance (1/n) equals the jackknife covariance."""
    n = yd.shape[0]
    Z = (yd - yd.mean(0)) * math.sqrt(n - 1)
    S = Z.T @ Z / n
    sd = np.sqrt(np.maximum(np.diag(S), 1e-300))
    X = Z / sd                                  # standardised samples
    R = X.T @ X / n
    # variance of the sample correlations: Var(r_ij) ~ n/(n-1)^3 sum_k (w_kij - mean w_ij)^2
    Wk = X[:, :, None] * X[:, None, :]
    wbar = Wk.mean(0)
    var_r = n / (n - 1) ** 3 * ((Wk - wbar) ** 2).sum(0)
    off = ~np.eye(R.shape[0], dtype=bool)
    lam = float(np.clip(var_r[off].sum() / max((R[off] ** 2).sum(), 1e-300), 0.0, 1.0))
    Rs = R.copy()
    Rs[off] *= (1 - lam)
    return Rs * np.outer(sd, sd), lam


def gls(y, X, Pm):
    A = X.T @ Pm @ X
    Ai = np.linalg.pinv(A)
    b = Ai @ X.T @ Pm @ y
    res = y - X @ b
    return b, Ai, float(res @ Pm @ res)


def part2d(out, exp, work, n_mc=4000):
    import run_v51 as RV
    from v51lib import d2, load2d, estimators as es
    from v4lib import core as c4, stats as st4

    cfg = d2.Cfg()
    cache = os.path.join(work, "cache")
    cdm, wdm = RV.models_2d(exp)
    log("2d models", cdm, list(wdm))
    C = load2d.load_model(cdm, cache)
    v4c = cfg.v4()
    edges = c4.xgrid(v4c)
    xc = np.sqrt(edges[:-1] * edges[1:])
    NP = cfg.npatch ** 2
    wts = st4.boot_weights(st4.rng_for(cfg.seed, "patch|v5"), NP, cfg.n_boot_curve)
    pcC = d2.patch_of(C, cfg.npatch)
    counts = {}       # (sample, def) -> {mhm: (cu, wu, valid)}
    for mhm, wd in wdm.items():
        W = load2d.load_model(wd, cache)
        pwW = d2.patch_of(W, cfg.npatch)
        valid = edges[:-1] * mhm >= cfg.m_complete * (1 - 1e-9)
        for d, (mc, mw) in dict(fof=(C.h_nfof, W.h_nfof), excl=(C.h_mcen, W.h_mcen), incl=(C.h_incl, W.h_incl)).items():
            counts.setdefault(("field", d), {})[mhm] = (c4.unit_hist(mc / mhm, pcC, NP, edges), c4.unit_hist(mw / mhm, pwW, NP, edges), valid)
        # sub_all (as d2.curves_sub)
        hc, hw, _ = c4.pair_hosts(C, W, v4c)
        sat_c, hrow_c = c4.counted_sats(C)
        sat_w, hrow_w = c4.counted_sats(W)
        n_pairs = len(hc)
        unit_of_c = np.full(len(C.h_id), -1, np.int64); unit_of_c[hc] = np.arange(n_pairs)
        unit_of_w = np.full(len(W.h_id), -1, np.int64); unit_of_w[hw] = np.arange(n_pairs)
        ic = np.where(sat_c & (unit_of_c[np.where(hrow_c >= 0, hrow_c, 0)] >= 0))[0]
        iw = np.where(sat_w & (unit_of_w[np.where(hrow_w >= 0, hrow_w, 0)] >= 0))[0]
        patch_unit = pcC[hc]
        pc_, pw_ = patch_unit[unit_of_c[hrow_c[ic]]], patch_unit[unit_of_w[hrow_w[iw]]]
        for d, (mc, mw) in dict(excl=(C.b_mpeak, W.b_mpeak), incl=(C.b_mpeak_incl, W.b_mpeak_incl)).items():
            counts.setdefault(("sub_all", d), {})[mhm] = (c4.unit_hist(mc[ic] / mhm, pc_, NP, edges), c4.unit_hist(mw[iw] / mhm, pw_, NP, edges), valid)
        log("  loaded", mhm)
        del W
    ref = {}
    with open(os.path.join(RUNS, "analysis_v51", "c5_universality.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["suite"] == "c5_universality_seed1":
                ref[(r["sample"], r["definition"], r["x_range"])] = r
    rows, J = [], {}
    for (samp, d), byM in counts.items():
        keys = sorted(byM)
        t = np.log10(np.array(keys, float))
        for tag, xmax, xmin in (("x_le_10", 10.0, 0.0), ("x_le_30", 30.0, 0.0), ("x_0p5_to_10", 10.0, 0.5)):
            ent = []                     # (model index, bin)
            for m, k in enumerate(keys):
                cu, wu, valid = byM[k]
                y = ratio_from(cu, wu)
                use = valid & (cu.sum(0) >= cfg.min_ncdm_univ) & (xc <= xmax * 1.0001) & (xc >= xmin * 0.9999) & np.isfinite(y)
                ent += [(m, j) for j in np.where(use)[0]]
            cnt = {}
            for m, j in ent:
                cnt[j] = cnt.get(j, 0) + 1
            ent = [(m, j) for m, j in ent if cnt[j] >= 2]
            bins = sorted({j for _, j in ent})
            N = len(ent)
            CU = np.stack([byM[keys[m]][0][:, j] for m, j in ent], 1)     # (100, N) counts per entry
            WU = np.stack([byM[keys[m]][1][:, j] for m, j in ent], 1)
            y = ratio_from(CU, WU)
            Yb = ratio_from(CU, WU, wts)
            okb = np.all(np.isfinite(Yb), 1)
            Yb = Yb[okb]
            nb = len(Yb)
            bi = {j: i for i, j in enumerate(bins)}
            X0 = np.zeros((N, len(bins)))
            for r_, (m, j) in enumerate(ent):
                X0[r_, bi[j]] = 1
            tc = np.array([t[m] for m, _ in ent]) - t.mean()
            X1 = np.column_stack([X0, tc])
            dof_c, dof_d = N - X0.shape[1], N - X1.shape[1]
            res = dict(n_entries=N, n_bins=len(bins), n_models=len(keys), n_boot=nb)
            # (a) original
            Cb = np.cov(Yb, rowvar=False)
            Pp, rank = es._pinv_psd(Cb)
            h_nb = (nb - rank - 2) / (nb - 1)
            _, _, chi_c = gls(y, X0, Pp * h_nb)
            b1, Ai1, chi_d = gls(y, X1, Pp * h_nb)
            res["a_original"] = dict(rank=rank, hartlap=h_nb, collapse_chi2=chi_c, dof=int(min(rank, N) - X0.shape[1]),
                                     p=es.chi2_sf(chi_c, int(min(rank, N) - X0.shape[1])), beta=float(b1[-1]), beta_err=float(math.sqrt(Ai1[-1, -1])))
            # (b) Hartlap with 100 units
            h_u = (NP - N - 2) / (NP - 1)
            _, _, chi_c = gls(y, X0, Pp * h_u)
            b1, Ai1, _ = gls(y, X1, Pp * h_u)
            res["b_hartlap_units"] = dict(hartlap=h_u, collapse_chi2=chi_c, dof=dof_c, p=es.chi2_sf(chi_c, dof_c) if h_u > 0 else None,
                                          beta=float(b1[-1]), beta_err=float(math.sqrt(Ai1[-1, -1])))
            # (c) jackknife + shrinkage
            yd = jackknife_pseudo(CU, WU)
            Cj, _ = jk_cov(yd)
            Cs, lam = shrink_corr(yd)
            Ps = np.linalg.inv(Cs)
            _, _, chi_c = gls(y, X0, Ps)
            b1, Ai1, chi_d = gls(y, X1, Ps)
            beta_s = float(b1[-1])
            ev = np.linalg.eigvalsh(Cj)
            res["c_jk_shrunk"] = dict(lambda_shrink=lam, jk_cov_condition=float(ev.max() / max(ev.min(), 1e-300)),
                                      jk_over_boot_diag_median=float(np.median(np.diag(Cj) / np.diag(Cb))),
                                      collapse_chi2=chi_c, dof=dof_c, p_chi2=es.chi2_sf(chi_c, dof_c), beta=beta_s, beta_err_gls=float(math.sqrt(Ai1[-1, -1])))
            # (d) bootstrap of the whole test (covariance re-estimated per replicate)
            Tn, Bs, Bd = [], [], []
            wv = wts[okb]
            for b in range(nb):
                ydb = jackknife_pseudo(CU, WU, wv[b])
                if not np.all(np.isfinite(ydb)):
                    continue
                Csb, _ = shrink_corr(ydb)
                Pb = np.linalg.inv(Csb)
                yb = Yb[b]
                _, _, Tb = gls(yb - y, X0, Pb)           # null imposed by centring
                Tn.append(Tb)
                bb, _, _ = gls(yb, X1, Pb)
                Bs.append(bb[-1])
                # fixed-weight (diagonal) paired slope as in the paper, for comparison
            Tn, Bs = np.array(Tn), np.array(Bs)
            T0 = res["c_jk_shrunk"]["collapse_chi2"]
            sd_b = float(np.std(Bs, ddof=1))
            res["d_boot_calibrated"] = dict(n_rep=int(len(Tn)), collapse_chi2=T0, p_boot=float((1 + (Tn >= T0).sum()) / (len(Tn) + 1)),
                                            null_T_mean=float(Tn.mean()), null_T_q50=float(np.median(Tn)), null_T_q95=float(np.percentile(Tn, 95)),
                                            null_T_q99=float(np.percentile(Tn, 99)), null_T_max=float(Tn.max()), dof=dof_c,
                                            beta=beta_s, beta_boot_sd=sd_b, z_boot=beta_s / sd_b if sd_b > 0 else None,
                                            beta_boot_16=float(np.percentile(Bs, 16)), beta_boot_84=float(np.percentile(Bs, 84)),
                                            p_beta_boot_two_sided=float(min(1.0, 2 * min((Bs - Bs.mean() + beta_s <= 0).mean(), (Bs - Bs.mean() + beta_s >= 0).mean()) + 1 / len(Bs))))
            # (e) Monte Carlo calibration of the ORIGINAL statistic (a) under a Gaussian null whose true
            # covariance is the bootstrap covariance Cb, with the covariance re-estimated from 100 units
            # (Wishart, 99 dof) in each simulation, as for 100 patches.
            rng = np.random.default_rng([20261130, len(rows)])
            Lc = np.linalg.cholesky(Cb + 1e-12 * np.eye(N) * np.trace(Cb) / N)
            Tm, Zm = [], []
            for _ in range(n_mc):
                e = Lc @ rng.standard_normal(N)
                Zs = (Lc @ rng.standard_normal((N, NP))).T
                S = np.cov(Zs, rowvar=False)
                Ps_, rk = es._pinv_psd(S)
                Ps_ *= (nb - rk - 2) / (nb - 1)
                _, _, Tc = gls(e, X0, Ps_)
                bz, Az, _ = gls(e, X1, Ps_)
                Tm.append(Tc); Zm.append(bz[-1] / math.sqrt(Az[-1, -1]))
            Tm, Zm = np.array(Tm), np.array(Zm)
            res["e_mc_original"] = dict(n_sim=n_mc, collapse_chi2=res["a_original"]["collapse_chi2"],
                                        p_mc=float((1 + (Tm >= res["a_original"]["collapse_chi2"]).sum()) / (n_mc + 1)),
                                        null_T_mean=float(Tm.mean()), null_T_q95=float(np.percentile(Tm, 95)), dof=res["a_original"]["dof"],
                                        z_gls=res["a_original"]["beta"] / res["a_original"]["beta_err"], null_z_sd=float(Zm.std(ddof=1)),
                                        p_z_mc=float((1 + (np.abs(Zm) >= abs(res["a_original"]["beta"] / res["a_original"]["beta_err"])).sum()) / (n_mc + 1)))
            # (f) contrast space: the collapse chi-square equals z' (Q' S Q)^-1 z for z = Q' y with Q an
            # orthonormal basis of the within-bin contrasts (Helmert, per bin). Estimating and shrinking the
            # covariance of z (not of y) removes the shared-CDM-denominator correlation between models
            # before shrinkage, so shrinking towards the diagonal does not throw away the information
            # that the collapse test uses.
            Q = []
            for j in bins:
                idx = [r_ for r_, (m, jj) in enumerate(ent) if jj == j]
                for i in range(1, len(idx)):
                    q = np.zeros(N)
                    q[idx[:i]] = 1.0
                    q[idx[i]] = -float(i)
                    Q.append(q / math.sqrt(i * (i + 1)))
            Q = np.array(Q).T                                   # (N, dof_c)
            z, u = Q.T @ y, Q.T @ tc
            zd = yd @ Q
            Sz_jk, _ = jk_cov(zd)
            Sz, lam_z = shrink_corr(zd)

            def ctest(zv, S):
                Pz = np.linalg.inv(S)
                T = float(zv @ Pz @ zv)
                a_ = float(u @ Pz @ u)
                bt = float(u @ Pz @ zv) / a_
                return T, bt, 1.0 / math.sqrt(a_), float((zv - bt * u) @ Pz @ (zv - bt * u))
            h_z = (NP - dof_c - 2) / (NP - 1)
            T_jk, b_jk, e_jk, _ = ctest(z, Sz_jk / h_z)
            T_s, b_s, e_s, Td_s = ctest(z, Sz)
            Tn2, Bn2, Tn3, Tn4, Bn4 = [], [], [], [], []
            for b in range(nb):
                ydb = jackknife_pseudo(CU, WU, wv[b])
                if not np.all(np.isfinite(ydb)):
                    continue
                Szb, _ = shrink_corr(ydb @ Q)
                zb = Q.T @ Yb[b]
                Tb, _, _, _ = ctest(zb - z, Szb)
                _, bb, _, _ = ctest(zb, Szb)
                Tn2.append(Tb); Bn2.append(bb)
                Sjb, _ = jk_cov(ydb @ Q)                      # unshrunk (conservative: replicates have ~63 distinct patches)
                Tj, _, _, _ = ctest(zb - z, Sjb / h_z)
                Tn3.append(Tj)
                # round 4: duplicated patches deleted together (distinct-unit jackknife) -- sensitivity check
                ydd = jackknife_pseudo_distinct(CU, WU, wv[b])
                if np.all(np.isfinite(ydd)):
                    Szd, _ = shrink_corr(ydd @ Q)
                    Td, _, _, _ = ctest(zb - z, Szd)
                    _, bd, _, _ = ctest(zb, Szd)
                    Tn4.append(Td); Bn4.append(bd)
            Tn2, Bn2, Tn3, Tn4, Bn4 = np.array(Tn2), np.array(Bn2), np.array(Tn3), np.array(Tn4), np.array(Bn4)
            sd2 = float(np.std(Bn2, ddof=1))
            res["f_contrast"] = dict(dof=dof_c, jk_hartlap100=dict(hartlap=h_z, collapse_chi2=T_jk, p=es.chi2_sf(T_jk, dof_c), beta=b_jk, beta_err=e_jk,
                                                                   p_boot_conservative=float((1 + (Tn3 >= T_jk).sum()) / (len(Tn3) + 1)),
                                                                   null_T_median=float(np.median(Tn3))),
                                     shrunk=dict(lambda_shrink=lam_z, collapse_chi2=T_s, p_chi2=es.chi2_sf(T_s, dof_c), beta=b_s, beta_err_gls=e_s,
                                                 drift_chi2=Td_s, delta_chi2_drift=T_s - Td_s),
                                     boot=dict(n_rep=int(len(Tn2)), p_boot=float((1 + (Tn2 >= T_s).sum()) / (len(Tn2) + 1)), null_T_mean=float(Tn2.mean()),
                                               null_T_q95=float(np.percentile(Tn2, 95)), null_T_q99=float(np.percentile(Tn2, 99)),
                                               beta_boot_sd=sd2, z_boot=b_s / sd2 if sd2 > 0 else None,
                                               beta_boot_16=float(np.percentile(Bn2, 16)), beta_boot_84=float(np.percentile(Bn2, 84)),
                                               beta_boot_median=float(np.median(Bn2)),
                                               distinct_unit_jackknife=dict(n_rep=int(len(Tn4)), p_boot=float((1 + (Tn4 >= T_s).sum()) / (len(Tn4) + 1)),
                                                                            null_T_mean=float(Tn4.mean()), beta_boot_sd=float(np.std(Bn4, ddof=1)),
                                                                            beta_boot_16=float(np.percentile(Bn4, 16)), beta_boot_84=float(np.percentile(Bn4, 84)))))
            r0 = ref.get((samp, d, tag), {})
            res["v51_reference"] = {k: fnum(r0.get(k)) for k in ("collapse_chi2", "collapse_dof", "collapse_p", "drift_beta_per_dex", "drift_beta_err", "drift_z_gls", "drift_z_paired_boot")} if r0 else None
            J.setdefault(samp, {}).setdefault(d, {})[tag] = res
            a, bh, c, dd, em, fc = res["a_original"], res["b_hartlap_units"], res["c_jk_shrunk"], res["d_boot_calibrated"], res["e_mc_original"], res["f_contrast"]
            rows.append([samp, d, tag, N, len(bins), a["collapse_chi2"], a["dof"], a["p"], a["beta"], a["beta_err"],
                         em["p_mc"], em["null_T_mean"], em["null_z_sd"], em["p_z_mc"],
                         r0.get("collapse_chi2"), r0.get("drift_beta_per_dex"), r0.get("drift_z_paired_boot"),
                         bh["hartlap"], bh["collapse_chi2"], bh["p"], bh["beta_err"],
                         c["lambda_shrink"], c["collapse_chi2"], c["p_chi2"], c["beta"], c["beta_err_gls"],
                         dd["p_boot"], dd["null_T_mean"], dd["null_T_q95"], dd["beta_boot_sd"], dd["z_boot"], dd["beta_boot_16"], dd["beta_boot_84"],
                         fc["jk_hartlap100"]["collapse_chi2"], fc["jk_hartlap100"]["p"], fc["jk_hartlap100"]["p_boot_conservative"], fc["jk_hartlap100"]["beta"], fc["jk_hartlap100"]["beta_err"],
                         fc["shrunk"]["lambda_shrink"], fc["shrunk"]["collapse_chi2"], fc["shrunk"]["p_chi2"], fc["boot"]["p_boot"], fc["boot"]["null_T_mean"],
                         fc["shrunk"]["beta"], fc["shrunk"]["beta_err_gls"], fc["boot"]["beta_boot_sd"], fc["boot"]["z_boot"]])
            log(f"  {samp:8s}{d:6s}{tag:12s} N={N} orig {a['collapse_chi2']:.1f}/{a['dof']} | hartlap100 {bh['collapse_chi2']:.1f} p={bh['p']} | "
                f"shrunk lam={c['lambda_shrink']:.2f} {c['collapse_chi2']:.1f} p_chi2={c['p_chi2']:.3g} p_boot={dd['p_boot']:.4f} (null mean {dd['null_T_mean']:.1f}) | "
                f"beta {c['beta']:+.4f} gls_err {c['beta_err_gls']:.4f} boot_sd {dd['beta_boot_sd']:.4f} | MC(orig) p={em['p_mc']:.4f} null mean {em['null_T_mean']:.1f} z_sd {em['null_z_sd']:.2f}"
                f" || contrast: jk+H100 {fc['jk_hartlap100']['collapse_chi2']:.1f} p={fc['jk_hartlap100']['p']:.3g} p_boot_cons={fc['jk_hartlap100']['p_boot_conservative']:.4f}; shrunk lam={fc['shrunk']['lambda_shrink']:.2f} "
                f"{fc['shrunk']['collapse_chi2']:.1f}/{dof_c} p_chi2={fc['shrunk']['p_chi2']:.3g} p_boot={fc['boot']['p_boot']:.4f} (null mean {fc['boot']['null_T_mean']:.1f}); "
                f"beta {fc['shrunk']['beta']:+.4f} gls {fc['shrunk']['beta_err_gls']:.4f} boot {fc['boot']['beta_boot_sd']:.4f}")
    wcsv(os.path.join(out, "univ2d.csv"), ["sample", "definition", "x_range", "n_entries", "n_bins",
                                           "a_chi2", "a_dof", "a_p", "a_beta", "a_beta_err",
                                           "e_p_mc_of_a", "e_null_T_mean_of_a", "e_null_sd_of_z_gls", "e_p_z_gls_mc", "v51_chi2", "v51_beta", "v51_z_paired_boot",
                                           "b_hartlap100", "b_chi2", "b_p", "b_beta_err",
                                           "c_lambda", "c_chi2", "c_p_chi2", "c_beta", "c_beta_err_gls",
                                           "d_p_boot", "d_null_T_mean", "d_null_T_q95", "d_beta_boot_sd", "d_z_boot", "d_beta_16", "d_beta_84",
                                           "f_jk_h100_chi2", "f_jk_h100_p", "f_jk_h100_p_boot_cons", "f_jk_h100_beta", "f_jk_h100_beta_err",
                                           "f_lambda", "f_chi2", "f_p_chi2", "f_p_boot", "f_null_T_mean", "f_beta", "f_beta_err_gls", "f_beta_boot_sd", "f_z_boot"], rows)
    J["meta"] = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), script="analysis/v52/suppression_clean.py --part 2d", suite="2D seed 1, 6144^2 (exp-v4)",
                     units="10 x 10 box patches (100)", n_boot=int(cfg.n_boot_curve), stream="patch|v5",
                     note="(a) reproduces run_v51 gls_universality; (b) Hartlap factor with 100 units; (c) delete-one-patch jackknife covariance, correlations shrunk to identity "
                          "(Schaefer-Strimmer target D, Ledoit-Wolf intensity); (d) bootstrap calibration of (c) with the covariance re-estimated in every replicate")
    with open(os.path.join(out, "univ2d.json"), "w", encoding="utf-8") as f:
        json.dump(jsonable(J), f, indent=1)
    log("written 2d")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("3d", "2d"))
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52\suppression")
    ap.add_argument("--root3d", default=r"C:\cosmo-runs\exp-3d")
    ap.add_argument("--exp", default=r"D:\cosmo-runs\experiments\exp-v4")
    ap.add_argument("--work", default=r"D:\cosmo-runs\analysis_v5_work")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.part == "3d":
        part3d(a.out, a.root3d)
    else:
        part2d(a.out, a.exp, a.work)


if __name__ == "__main__":
    main()

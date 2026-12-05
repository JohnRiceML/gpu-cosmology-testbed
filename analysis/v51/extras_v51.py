#!/usr/bin/env python
r"""v5.1 re-analysis items that are not part of the v5 table pipeline (run_v51.py). Read-only on
every run directory; writes CSV/JSON tables into --out (default C:\cosmo-runs\analysis_v51).

    python -I extras_v51.py [--only sph,regime,cdef,select,calib,nmin60,rerundiag,steps]

Blocks
  sph       Lagrangian-sphericity (Lovell et al. 2014) + Wang & White (2007) M_lim cleaning of the
            3D catalogues from the a = 1 dense ID maps (ID = i + n (j + n k) gives the initial lattice
            position); C1/C2 (and the catalogue M200c/FoF double ratio) and the satellite double ratios
            recomputed on the cleaned samples.                               -> e1_spurious_*.csv
  regime    3D WDM physical regime: M_hm [Msun/h], k_hm, thermal-relic m_WDM (Viel et al. 2005),
            sigma and peak height nu(M_hm) with/without the WDM transfer and the box cut, M_lim^WW.
                                                                             -> e2_wdm_regime.csv
  cdef      CDM baseline c_def = median(M_def/M_FoF)_CDM on the window pairs, and M50/c_def.
                                                                             -> e3_cdef.csv
  select    CDM-anchored accounting, Manski bounds on the median, CDM-only / WDM-only window
            selection.                                                       -> e4_selection.csv
  calib     bootstrap-error calibration against the seed-to-seed scatter; Holm families.
                                                                             -> e5_boot_calibration.csv, e5_holm.csv
  nmin60    native n_min = 60 vs add-back on the ten 3072^2 seeds (finder re-runs at a = 1).
                                                                             -> e6_nmin60.csv
  rerundiag production (tree) vs a = 1 re-run (f_esc = e) pair samples, 2D seed 1.  -> e7_rerun_vs_production.csv
  steps     3D step statistics from steps.csv of every v5 run.               -> e8_steps_3d.csv
"""
import argparse, csv, glob, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v3d"))
sys.path.insert(0, os.path.join(HERE, "..", "v4"))
import numpy as np  # noqa: E402
from v51lib import d2, d3, estimators as es, load2d  # noqa: E402
from v3dlib import io as io3, tf as tf3, match as mt3  # noqa: E402
import run_v51 as RV  # noqa: E402

S_CUT = 0.16           # Lovell et al. (2014) sphericity threshold
MLIM_FAC = 0.5         # Lovell et al. (2014): spurious if M_peak < 0.5 M_lim
OMEGA_B = 0.045


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def wcsv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else (f"{v:.6g}" if isinstance(v, float) else v) for v in r])


DRC = ["n", "ratio", "lo", "hi", "gmean", "gmean_lo", "gmean_hi", "frac_tie", "p_sub", "cond_mean_ln", "n_clusters", "cluster_wilcoxon_p", "status"]


def drr(x):
    x = x or {}
    return [x.get(c) for c in DRC]


# ============================================================================ Lagrangian shapes
def lagrangian_sphericity(owner, n_side, n_owner):
    """s = c/a (sqrt of the smallest over the largest eigenvalue of the second-moment tensor) of
    the initial-lattice positions of the particles owned by each object; owner[id] = object or -1.
    Periodic unwrapping about the object's first particle. NaN for objects with < 4 particles."""
    ids = np.flatnonzero(owner >= 0)
    o = owner[ids]
    srt = np.argsort(o, kind="stable")
    ids, o = ids[srt], o[srt]
    cnt = np.bincount(o, minlength=n_owner)
    first = np.searchsorted(o, np.arange(n_owner))
    first = np.minimum(first, max(len(o) - 1, 0))
    n = n_side
    q = np.empty((len(ids), 3), np.float64)
    q[:, 0] = ids % n; q[:, 1] = (ids // n) % n; q[:, 2] = ids // (n * n)
    ref = q[first[o]]
    d = (q - ref + n / 2) % n - n / 2
    del q, ref
    S1 = np.stack([np.bincount(o, weights=d[:, i], minlength=n_owner) for i in range(3)], 1)
    S2 = np.zeros((n_owner, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            S2[:, i, j] = S2[:, j, i] = np.bincount(o, weights=d[:, i] * d[:, j], minlength=n_owner)
    s = np.full(n_owner, np.nan)
    ok = cnt >= 4
    c = cnt[ok][:, None, None].astype(float)
    m = S1[ok] / c[:, :, 0]
    cov = S2[ok] / c - m[:, :, None] * m[:, None, :]
    ev = np.linalg.eigvalsh(cov)
    s[ok] = np.sqrt(np.maximum(ev[:, 0], 0) / np.maximum(ev[:, 2], 1e-30))
    return s, cnt


def run_copy(M, **over):
    d = dict(M.__dict__)
    d.update(over)
    return io3.Run(d)


def mlim_of(W):
    kp = tf3.k_peak(W, OMEGA_B)
    return tf3.m_lim_particles(W, kp)


def block_sph(out_dir, root, cfg):
    suites = RV.discover_3d(root)
    rows_main, rows_diag, rows_sat = [], [], []
    pooled = {}      # (M_hm, variant, quantity) -> list of (lr, units, sub)
    for key, runs in sorted(suites.items()):
        seed, n_side, box, binv = key
        if binv != "v5":
            continue
        cdm = [r for r in runs if r[2] == 0]
        if len(cdm) != 1:
            continue
        label = f"seed{seed}_n{n_side}_L{box:g}_v5"
        row128 = n_side == 128 and abs(box - 20) < 1e-6
        log("sph", label)
        C = io3.load(cdm[0][1], cdm[0][0])
        scC, gcC = C.maps()
        sC_sub, nC_sub = lagrangian_sphericity(scC, C.n_side, len(C.s_n))
        del scC
        for wname, wf, mhm in sorted((r for r in runs if r[2] > 0), key=lambda r: r[2]):
            W = io3.load(wf, wname)
            scW, gcW = W.maps()
            sW_sub, _ = lagrangian_sphericity(scW, W.n_side, len(W.s_n))
            sW_grp, _ = lagrangian_sphericity(gcW, W.n_side, len(W.h_nfof))
            del scW, gcW
            mlim = mlim_of(W)
            # satellites at a = 1 (as d3.satellites_a1) and their peak masses
            kC = ~C.s_cen & (C.s_gid >= 0)
            kW = ~W.s_cen & (W.s_gid >= 0)
            brW = W.s_branch[kW]
            mpkW = np.where(brW >= 0, W.b_mpeak[np.maximum(brW, 0)], W.s_n[kW])
            shapeW = ~(sW_sub[kW] >= S_CUT)                   # NaN (too few particles) counts as failing
            massW = mpkW < MLIM_FAC * mlim
            shapeC = ~(sC_sub[kC] >= S_CUT)
            P0 = d3.prepare(C, W, cfg)
            kwin = d3.window_mask(W.h_nfof[P0["iw"]], C.h_nfof[P0["ic"]], mhm, cfg)
            a_w, b_c = P0["iw"][kwin], P0["ic"][kwin]
            inwinW = np.isin(W.s_gid[kW], a_w); inwinC = np.isin(C.s_gid[kC], b_c)
            for tag, fl, inw, mpk, ss in (("wdm", shapeW | massW, inwinW, mpkW, W.s_n[kW]), ("cdm", shapeC, inwinC, C.s_n[kC], C.s_n[kC])):
                for lo_, hi_, bn in ((20, 50, "20-50"), (50, max(mlim, 50), "50-M_lim"), (max(mlim, 50), 1e12, ">=M_lim")):
                    kk = inw & (ss >= lo_) & (ss < hi_)
                    rows_diag.append([label, mhm, mlim, tag, bn, int(kk.sum()), float(fl[kk].mean()) if kk.any() else None,
                                      float(shapeW[kk].mean()) if (tag == "wdm" and kk.any()) else (float(shapeC[kk].mean()) if kk.any() else None),
                                      float(massW[kk].mean()) if (tag == "wdm" and kk.any()) else None])
                tot = ss[inw].sum()
                rows_diag.append([label, mhm, mlim, tag, "mass fraction of subtracted satellites flagged", int(inw.sum()),
                                  float(ss[inw & fl].sum() / tot) if tot > 0 else None, None, None])
            ncen_flag = int((~(sW_grp[a_w] >= S_CUT)).sum())
            variants = {
                "none": (np.zeros(kW.sum(), bool), np.zeros(kC.sum(), bool), False),
                "L14_wdm": (shapeW | massW, np.zeros(kC.sum(), bool), True),          # Lovell et al. 2014 rule, WDM only
                "L14_sym": (shapeW | massW, shapeC, True),                            # + shape cut on CDM satellites
                "shape_both": (shapeW, shapeC, True),
                "mass_wdm": (massW, np.zeros(kC.sum(), bool), False),
            }
            for vn, (flW, flC, drop_cen) in variants.items():
                addW = np.bincount(W.s_gid[kW][flW], weights=W.s_n[kW][flW], minlength=len(W.h_nfof))
                addC = np.bincount(C.s_gid[kC][flC], weights=C.s_n[kC][flC], minlength=len(C.h_nfof))
                Wc = run_copy(W, h_excl=np.where(W.h_excl > 0, W.h_excl + addW, W.h_excl))
                Cc = run_copy(C, h_excl=np.where(C.h_excl > 0, C.h_excl + addC, C.h_excl))
                P = dict(P0)
                P["C"], P["W"] = Cc, Wc
                if drop_cen:
                    keep = sW_grp[P0["iw"]] >= S_CUT
                    P["iw"], P["ic"] = P0["iw"][keep], P0["ic"][keep]
                P["sat_w"] = (W.s_gid[kW][~flW].astype(np.int64), W.s_n[kW][~flW].astype(float))
                P["sat_c"] = (C.s_gid[kC][~flC].astype(np.int64), C.s_n[kC][~flC].astype(float))
                c1 = d3.field_double_ratios(P, cfg, label + "|sph|" + vn)
                c2 = d3.depth_tests(P, cfg, label + "|sph|" + vn)
                for q, x in (("excl_over_fof", c1["excl_over_fof"]), ("m200c_over_fof", c1["m200c_over_fof"]),
                             ("depth_R15", c2["depth_R15"]), ("depth_R12.5", c2["depth_R12.5"]), ("depth_R50", c2.get("depth_R50"))):
                    if not x:
                        continue
                    rows_main.append([label, mhm, mlim, vn, q, ncen_flag if drop_cen else 0] + drr(x))
                if row128:
                    o = c1["_obj"]
                    pooled.setdefault((mhm, vn, "excl_over_fof"), []).append((o["excl_over_fof"], o["units"], o["sub_excl"]))
                    pooled.setdefault((mhm, vn, "m200c_over_fof"), []).append((o["m200c_over_fof"], o["units"], None))
                    for q in ("depth_R15", "depth_R12.5"):
                        pooled.setdefault((mhm, vn, q), []).append((c2[q]["_lr"], c2[q]["_units"], c2[q]["_sub"]))
            # satellites: drop WDM satellites flagged at a = 1 (shape of the surviving remnant, M_peak < 0.5 M_lim)
            so = d3.sub_same_objects(C, W, cfg, label)
            ob = so.get("_obj") or {}
            if ob and len(ob.get("units", [])):
                endW = W.b_end_sid[ob["w_branch"]]
                endC = C.b_end_sid[ob["c_branch"]]
                fw = ~(sW_sub[endW] >= S_CUT) | (W.b_mpeak[ob["w_branch"]] < MLIM_FAC * mlim)
                fc = ~(sC_sub[endC] >= S_CUT)
                for vn, keep in (("none", np.ones(len(fw), bool)), ("L14_wdm", ~fw), ("L14_sym", ~fw & ~fc)):
                    for q in ("excl_pre_over_incl_pre", "excl_pre_over_fof_pre", "excl_a1_over_excl_pre"):
                        sb = ob["sub_pre"][keep] if q != "excl_a1_over_excl_pre" else None
                        x = es.combined_median([(ob[q][keep], ob["units"][keep], sb)], None, cfg.n_boot)
                        rows_sat.append([label, mhm, mlim, vn, q, int(fw.sum()), int(fc.sum())] + drr(x))
                        if row128:
                            pooled.setdefault((mhm, vn, "sat:" + q), []).append((ob[q][keep], ob["units"][keep], sb))
            del W, Wc, P, P0
        del C
    for (mhm, vn, q), g in sorted(pooled.items(), key=lambda t: (t[0][0], t[0][1], t[0][2])):
        x = es.combined_median(g, None, cfg.n_boot)
        if q.startswith("sat:"):
            rows_sat.append(["128^3/L20 seeds combined", mhm, None, vn, q[4:], None, None] + drr(x))
        else:
            rows_main.append(["128^3/L20 seeds combined", mhm, None, vn, q, None] + drr(x))
    wcsv(os.path.join(out_dir, "e1_spurious_centrals.csv"), ["suite", "M_hm", "M_lim_WW", "variant", "quantity", "n_wdm_centrals_flagged"] + DRC, rows_main)
    wcsv(os.path.join(out_dir, "e1_spurious_satellites.csv"), ["suite", "M_hm", "M_lim_WW", "variant", "quantity", "n_wdm_sat_flagged", "n_cdm_sat_flagged"] + DRC, rows_sat)
    wcsv(os.path.join(out_dir, "e1_spurious_diagnostics.csv"), ["suite", "M_hm", "M_lim_WW", "run", "satellite_mass_bin", "n_sats_in_window_centrals",
                                                                "frac_flagged", "frac_shape_lt_0.16", "frac_mpeak_lt_half_Mlim"], rows_diag)


# ============================================================================ WDM regime
def sigma_tophat(R, k, pk):
    x = k * R
    w = 3 * (np.sin(x) - x * np.cos(x)) / x ** 3
    integ = k ** 3 * pk * w * w / (2 * math.pi ** 2)
    return math.sqrt(np.trapz(integ, np.log(k)))


def block_regime(out_dir, root):
    rows = []
    done = set()
    for key, runs in sorted(RV.discover_3d(root).items()):
        seed, n_side, box, binv = key
        if binv != "v5":
            continue
        for wname, wf, mhm in runs:
            if mhm <= 0:
                continue
            W = io3.load(wf, wname)
            tag = (n_side, box, mhm)
            if tag in done:
                continue
            done.add(tag)
            om, h = W.omega_m, W.h
            khm, alpha = tf3.k_hm(W), tf3.alpha(W)
            owdm = om - OMEGA_B
            m_wdm = (alpha / (0.049 * (owdm / 0.25) ** 0.11 * (h / 0.7) ** 1.22)) ** (-1 / 1.11)
            k = np.exp(np.linspace(math.log(1e-4), math.log(1e3), 20000))
            tc = tf3.t_eh_nowiggle(k, om, h, OMEGA_B)
            tw = (1 + (alpha * k) ** (2 * tf3.NU)) ** (-5 / tf3.NU)
            pc = k ** 0.965 * tc ** 2
            norm = (0.8 / sigma_tophat(8.0, k, pc)) ** 2
            pc = pc * norm
            pw = pc * tw ** 2
            nbar = W.n_side ** 3 / W.box ** 3
            Rhm = (3 * mhm / (4 * math.pi * nbar)) ** (1 / 3)
            kmin = 2 * math.pi / W.box
            cut = k >= kmin
            sig = dict(cdm=sigma_tophat(Rhm, k, pc), wdm=sigma_tophat(Rhm, k, pw),
                       cdm_box=sigma_tophat(Rhm, k[cut], pc[cut]), wdm_box=sigma_tophat(Rhm, k[cut], pw[cut]))
            # M_* (nu = 1, CDM, no box cut) in units of M_hm
            Rs = np.exp(np.linspace(math.log(0.05), math.log(20), 400))
            ss = np.array([sigma_tophat(r, k, pc) for r in Rs])
            Rstar = float(np.interp(0.0, np.log(ss[::-1] / 1.686), Rs[::-1]))
            Mstar_mp = 4 * math.pi / 3 * nbar * Rstar ** 3
            mlim = mlim_of(W)
            rows.append([f"{n_side}^3/L{box:g}", W.n_side, W.box, mhm, W.mp, mhm * W.mp, khm, alpha, m_wdm, Rhm,
                         sig["cdm"], 1.686 / sig["cdm"], 1.686 / sig["wdm"], 1.686 / sig["cdm_box"], 1.686 / sig["wdm_box"], Mstar_mp * W.mp, mhm / Mstar_mp, mlim, mlim / mhm])
    wcsv(os.path.join(out_dir, "e2_wdm_regime.csv"), ["suite", "n_side", "box_Mpc_h", "N_hm", "m_p_Msun_h", "M_hm_Msun_h", "k_hm_h_Mpc", "alpha_Mpc_h", "m_wdm_keV_Viel05",
                                                       "R_hm_Mpc_h", "sigma_cdm", "nu_cdm", "nu_wdm", "nu_cdm_boxcut", "nu_wdm_boxcut", "M_star_Msun_h", "M_hm_over_M_star",
                                                       "M_lim_WW_particles", "M_lim_over_M_hm"], rows)


# ============================================================================ c_def
def block_cdef(out_dir, root, cfg3, cfg2, work):
    rows = []
    q3 = {}
    with open(os.path.join(out_dir, "v3d_quantiles.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["sample"] == "field" and r["level"] == "M50" and r["status"] == "ok":
                q3[(r["suite"], float(r["M_hm"]), r["definition"])] = (float(r["M_over_Mhm"]), float(r["lo"]), float(r["hi"]))
    pool = {}
    for key, runs in sorted(RV.discover_3d(root).items()):
        seed, n_side, box, binv = key
        if binv != "v5":
            continue
        label = f"seed{seed}_n{n_side}_L{box:g}_v5"
        cdm = [r for r in runs if r[2] == 0][0]
        C = io3.load(cdm[1], cdm[0])
        for wname, wf, mhm in sorted((r for r in runs if r[2] > 0), key=lambda r: r[2]):
            W = io3.load(wf, wname)
            P = d3.prepare(C, W, cfg3)
            k = d3.window_mask(W.h_nfof[P["iw"]], C.h_nfof[P["ic"]], mhm, cfg3)
            b = P["ic"][k]
            for dname, arr in (("excl", C.h_excl), ("incl", C.h_incl), ("m200c", C.h_m200c), ("fof", C.h_nfof)):
                cd = float(np.median(arr[b] / C.h_nfof[b]))
                m50 = q3.get((label, mhm, dname))
                rows.append(["3D", label, mhm, dname, int(len(b)), cd] + (list(m50) + [m50[0] / cd] if m50 else [None] * 4))
                if n_side == 128 and abs(box - 20) < 1e-6:
                    pool.setdefault((mhm, dname), []).append(arr[b] / C.h_nfof[b])
    for (mhm, dname), lst in sorted(pool.items()):
        v = np.concatenate(lst)
        rows.append(["3D", "128^3/L20 seeds combined", mhm, dname, int(len(v)), float(np.median(v)), None, None, None, None])
    # 2D seed 1 (6144^2): M50 from results_v4.json (field fof / excl / incl)
    R4 = json.load(open(r"D:\cosmo-runs\experiments\exp-v4\analysis_v4\results_v4.json", encoding="utf-8"))
    cdm, wdm = RV.models_2d(r"D:\cosmo-runs\experiments\exp-v4")
    cache = os.path.join(work, "cache")
    C = load2d.load_model(cdm, cache)
    for mhm, wd in wdm.items():
        if mhm < 300:
            continue
        W = load2d.load_model(wd, cache)
        P = d2.prepare(C, W, cfg2)
        k = d2.window_mask(W.h_nfof[P["iw"]], C.h_nfof[P["ic"]], mhm, cfg2)
        b = P["ic"][k]
        for dname, arr in (("excl", C.h_mcen), ("incl", C.h_incl), ("fof", C.h_nfof)):
            cd = float(np.median(arr[b] / C.h_nfof[b]))
            q = (((R4.get("headline") or {}).get("quantiles_M_over_Mhm") or {}).get("field") or {}).get(dname, {}).get(f"{mhm:g}", {}).get("M50")
            m50 = (q["M"], q.get("lo"), q.get("hi")) if q and q.get("M") else None
            rows.append(["2D", "seed1_6144", mhm, dname, int(len(b)), cd] + (list(m50) + [m50[0] / cd] if m50 else [None] * 4))
    wcsv(os.path.join(out_dir, "e3_cdef.csv"), ["dim", "suite", "M_hm", "definition", "n_cdm_window", "c_def_median_Mdef_over_MFoF_CDM",
                                                "M50_over_Mhm", "M50_lo", "M50_hi", "M50_over_cdef_Mhm"], rows)


# ============================================================================ selection / attrition
def manski_median(lr, q):
    """Worst-case bounds on the median of a population of which a fraction q is unobserved."""
    lr = np.sort(np.asarray(lr, float))
    if q >= 0.5 or len(lr) == 0:
        return None, None
    lo = np.quantile(lr, (0.5 - q) / (1 - q))
    hi = np.quantile(lr, 0.5 / (1 - q))
    return math.exp(lo), math.exp(hi)


def selection_rows(label, C_nfof, C_excl, W_nfof, W_excl, iw, ic, units_c, mhm, cfg, rng):
    rows = []
    lo_edge, hi_edge = max(cfg.window[0] * mhm, cfg.m_complete), cfg.window[1] * mhm
    pop = np.flatnonzero((C_excl > 0) & (C_nfof >= lo_edge) & (C_nfof < hi_edge))
    # one WDM partner per CDM central (the heaviest WDM FoF group matched to it)
    o = np.lexsort((-W_nfof[iw], ic))
    first = np.r_[True, ic[o][1:] != ic[o][:-1]]
    iw1, ic1 = iw[o][first], ic[o][first]
    m = np.isin(ic1, pop)
    a, b = iw1[m], ic1[m]
    qmiss = 1 - len(b) / max(len(pop), 1)
    x = es.double_ratio(W_excl[a], W_nfof[a], C_excl[b], C_nfof[b], rng, cfg.n_boot, units_c[b])
    lr = np.log(W_excl[a] / C_excl[b]) - np.log(W_nfof[a] / C_nfof[b])
    blo, bhi = manski_median(lr, qmiss)
    rows.append([label, mhm, "CDM FoF window (CDM-anchored)", int(len(pop)), int(len(b)), qmiss] + drr(x) + [blo, bhi])
    kw = (np.sqrt(W_nfof[iw] * C_nfof[ic]) >= lo_edge) & (np.sqrt(W_nfof[iw] * C_nfof[ic]) < hi_edge)
    x = es.double_ratio(W_excl[iw[kw]], W_nfof[iw[kw]], C_excl[ic[kw]], C_nfof[ic[kw]], rng, cfg.n_boot, units_c[ic[kw]])
    rows.append([label, mhm, "geometric-mean window (baseline)", None, int(kw.sum()), None] + drr(x) + [None, None])
    kw = (W_nfof[iw] >= lo_edge) & (W_nfof[iw] < hi_edge)
    x = es.double_ratio(W_excl[iw[kw]], W_nfof[iw[kw]], C_excl[ic[kw]], C_nfof[ic[kw]], rng, cfg.n_boot, units_c[ic[kw]])
    rows.append([label, mhm, "WDM FoF window", None, int(kw.sum()), None] + drr(x) + [None, None])
    return rows


def block_select(out_dir, root, cfg3, cfg2, work):
    rows = []
    cdm, wdm = RV.models_2d(r"D:\cosmo-runs\experiments\exp-v4")
    cache = os.path.join(work, "cache")
    C = load2d.load_model(cdm, cache)
    for mhm, wd in wdm.items():
        if mhm not in (300.0, 1000.0, 3000.0):
            continue
        W = load2d.load_model(wd, cache)
        P = d2.prepare(C, W, cfg2)
        rows += selection_rows("2D seed1_6144", C.h_nfof, C.h_mcen, W.h_nfof, W.h_mcen, P["iw"], P["ic"], P["patch_c"], mhm, cfg2, None)
    for key, runs in sorted(RV.discover_3d(root).items()):
        seed, n_side, box, binv = key
        if binv != "v5" or not (n_side == 256 and abs(box - 40) < 1e-6):
            continue
        cd = [r for r in runs if r[2] == 0][0]
        C = io3.load(cd[1], cd[0])
        for wname, wf, mhm in sorted((r for r in runs if r[2] > 0), key=lambda r: r[2]):
            W = io3.load(wf, wname)
            P = d3.prepare(C, W, cfg3)
            rows += selection_rows("3D 256^3/L40", C.h_nfof, C.h_excl, W.h_nfof, W.h_excl, P["iw"], P["ic"], P["patch_c"], mhm, cfg3, None)
    wcsv(os.path.join(out_dir, "e4_selection.csv"), ["suite", "M_hm", "selection", "n_cdm_population", "n_pairs", "frac_cdm_unpaired"] + DRC + ["manski_median_lo", "manski_median_hi"], rows)


# ============================================================================ calibration and Holm
def block_calib(out_dir):
    c1 = list(csv.DictReader(open(os.path.join(out_dir, "c1_double_ratios.csv"), encoding="utf-8")))
    rows = []

    def get(s, m, q):
        r = [x for x in c1 if x["suite"] == s and x["M_hm"] == m and x["quantity"] == q]
        return r[0] if r and r[0]["ratio"] else None

    for dim, suites, ms in (("2D 3072^2 seeds 2-11", [f"seed{s}_3072" for s in range(2, 12)], ("250", "750")),
                            ("3D 128^3/L20 seeds 42-46", [f"seed{s}_n128_L20_v5" for s in range(42, 47)], ("300", "1000", "3000"))):
        for m in ms:
            for stat, pt, lo, hi in (("median", "ratio", "lo", "hi"), ("mean_ln", "gmean", "gmean_lo", "gmean_hi")):
                vals, hw = [], []
                for s in suites:
                    r = get(s, m, "excl_over_fof")
                    if r and r[pt] and r[lo] and r[hi]:
                        vals.append(math.log(float(r[pt])))
                        hw.append(0.5 * (math.log(float(r[hi])) - math.log(float(r[lo]))))
                if len(vals) >= 3:
                    sd = float(np.std(vals, ddof=1))
                    rows.append([dim, m, stat, len(vals), sd, float(np.median(hw)), float(np.median(hw)) / sd if sd > 0 else None])
    wcsv(os.path.join(out_dir, "e5_boot_calibration.csv"), ["suite", "M_hm", "statistic", "n_seeds", "seed_to_seed_sd_ln", "median_bootstrap_halfwidth_ln",
                                                             "bootstrap_over_seed_scatter"], rows)
    # Holm-Bonferroni within families (cluster-level Wilcoxon p-values)
    d3c = list(csv.DictReader(open(os.path.join(out_dir, "d3_v5_combined.csv"), encoding="utf-8")))

    def cp(row, m, q):
        r = [x for x in d3c if x["row"] == row and x["M_hm_own"] == m and x["quantity"] == q]
        return float(r[0]["cluster_wilcoxon_p"]) if r and r[0]["cluster_wilcoxon_p"] else None

    fams = {"3D satellites (pre-infall)": [(row, m, q) for q in ("sat:excl_pre_over_incl_pre", "sat:excl_pre_over_fof_pre")
                                           for row, ms in (("128^3/L20 seeds combined", ("300", "1000")), ("256^3/L40", ("300", "1000", "3000"))) for m in ms],
            "3D centrals excl/FoF": [(row, m, q) for q in ("excl_over_fof", "depth:depth_R15")
                                     for row, ms in (("128^3/L20 seeds combined", ("300", "1000", "3000")), ("256^3/L40", ("300", "1000", "3000")), ("256^3/L20", ("24000",))) for m in ms]}
    out = []
    for fam, tests in fams.items():
        ps = [cp(*t) for t in tests]
        adj = es.holm(ps)
        for t, p, a in zip(tests, ps, adj):
            out.append([fam, t[0], t[1], t[2], "cluster Wilcoxon", p, a])
    st = list(csv.DictReader(open(os.path.join(out_dir, "c5_seed_trends_3072.csv"), encoding="utf-8")))
    e6p = os.path.join(out_dir, "e6_nmin60.csv")
    fam = [(r["sample"] + " " + r["definition"], r["statistic"], float(r["p_t"])) for r in st
           if r["p_t"] and r["statistic"] == "curve_diff_heavy_minus_light" and "partner" not in r["definition"]]
    adj = es.holm([p for _, _, p in fam])
    for (a, b, p), q in zip(fam, adj):
        out.append(["2D ten-seed curve drifts (x <= 10)", a, "750-250", b, "t", p, q])
    wcsv(os.path.join(out_dir, "e5_holm.csv"), ["family", "row", "M_hm", "quantity", "test", "p_raw", "p_holm"], out)


# ============================================================================ native n_min = 60
def block_nmin60(out_dir, work, cfg2):
    root = os.path.join(work, "rerun2d_seeds")
    cache = os.path.join(work, "cache")
    rows, per = [], {}
    for s in range(2, 12):
        r20 = os.path.join(root, "nmin_20", f"seed{s}")
        r60 = os.path.join(root, "nmin_60", f"seed{s}")
        need = [os.path.join(r20, m, "subhalos", "subfind_meta.json") for m in ("cdm", "wdm_khm0.54", "wdm_khm0.31")] + \
               [os.path.join(r60, m, "subhalos", "subfind_meta.json") for m in ("cdm", "wdm_khm0.31")]
        if not all(os.path.isfile(p) for p in need):
            continue
        res = {}
        C20 = load2d.load_model(os.path.join(r20, "cdm"), cache)
        for tag, wdir, C in (("250_n20", os.path.join(r20, "wdm_khm0.54"), C20), ("750_n20", os.path.join(r20, "wdm_khm0.31"), C20),
                             ("750_n60", os.path.join(r60, "wdm_khm0.31"), None)):
            if C is None:
                C = load2d.load_model(os.path.join(r60, "cdm"), cache)
            W = load2d.load_model(wdir, cache)
            P = d2.prepare(C, W, cfg2)
            c1 = d2.field_double_ratios(P, cfg2, f"n60|{s}|{tag}")
            c2 = d2.depth_tests(P, cfg2, f"n60|{s}|{tag}", specs=[("depth_R12.5", dict(kind="particles", thr=W.mhm / 12.5))])
            res[tag] = (c1["excl_over_fof"], c2["depth_R12.5"])
            rows.append([s, tag, "native"] + drr(c1["excl_over_fof"]))
            rows.append([s, tag, "depth_R12.5 (add-back)"] + drr(c2["depth_R12.5"]))
        per[s] = dict(
            native60_minus_native20_250=math.log(res["750_n60"][0]["ratio"] / res["250_n20"][0]["ratio"]),
            addback_minus_native20_250=math.log(res["750_n20"][1]["ratio"] / res["250_n20"][0]["ratio"]),
            native60_minus_addback=math.log(res["750_n60"][0]["ratio"] / res["750_n20"][1]["ratio"]),
            mean_native60_minus_native20_250=res["750_n60"][0]["mean_ln"] - res["250_n20"][0]["mean_ln"],
            mean_addback_minus_native20_250=res["750_n20"][1]["mean_ln"] - res["250_n20"][0]["mean_ln"])
    summ = []
    for k in ("native60_minus_native20_250", "addback_minus_native20_250", "native60_minus_addback", "mean_native60_minus_native20_250", "mean_addback_minus_native20_250"):
        t = es.seed_trend({s: v[k] for s, v in per.items()})
        summ.append(["ten-seed paired", k, t.get("n"), t.get("mean"), t.get("sd"), t.get("sem"), t.get("t"), t.get("p_t")])
    wcsv(os.path.join(out_dir, "e6_nmin60.csv"), ["seed", "model_and_nmin", "test"] + DRC, rows)
    wcsv(os.path.join(out_dir, "e6_nmin60_summary.csv"), ["kind", "statistic_ln", "n_seeds", "mean", "sd", "sem", "t", "p_t"], summ)


# ============================================================================ re-run vs production
def block_rerundiag(out_dir, work, cfg2):
    cache = os.path.join(work, "cache")
    cdm, wdm = RV.models_2d(r"D:\cosmo-runs\experiments\exp-v4")
    rr = os.path.join(work, "rerun2d", "fesc_e")
    rc, rw = RV.models_2d(rr)
    Cp = load2d.load_model(cdm, cache); Cr = load2d.load_model(rc, cache)
    rows = []
    for mhm in (300.0, 1000.0, 3000.0):
        Wp = load2d.load_model(wdm[mhm], cache); Wr = load2d.load_model(rw[mhm], cache)
        out = {}
        for tag, C, W in (("production", Cp, Wp), ("rerun_a1", Cr, Wr)):
            P = d2.prepare(C, W, cfg2)
            k = d2.window_mask(W.h_nfof[P["iw"]], C.h_nfof[P["ic"]], mhm, cfg2)
            out[tag] = (set(zip(P["iw"][k].tolist(), P["ic"][k].tolist())), C, W)
        same_fof = bool(np.array_equal(Cp.h_nfof, Cr.h_nfof) and np.array_equal(Wp.h_nfof, Wr.h_nfof))
        same_cen_mass = float(np.mean(np.isclose(Wp.h_mcen, Wr.h_mcen))) if len(Wp.h_mcen) == len(Wr.h_mcen) else None
        same_cen_mass_c = float(np.mean(np.isclose(Cp.h_mcen, Cr.h_mcen))) if len(Cp.h_mcen) == len(Cr.h_mcen) else None
        pa, pb = out["production"][0], out["rerun_a1"][0]
        rows.append([mhm, len(pa), len(pb), len(pa & pb), len(pa - pb), len(pb - pa), same_fof, same_cen_mass_c, same_cen_mass])
    wcsv(os.path.join(out_dir, "e7_rerun_vs_production.csv"), ["M_hm", "n_pairs_production", "n_pairs_rerun", "n_common", "only_production", "only_rerun",
                                                               "identical_FoF_groups", "frac_cdm_groups_same_central_mass", "frac_wdm_groups_same_central_mass"], rows)


# ============================================================================ 3D step statistics
def block_steps(out_dir, root):
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        p = os.path.join(d, "steps.csv")
        if not os.path.isfile(p) or RV.binary_tag(os.path.basename(d)) != "v5":
            continue
        a, dl = [], []
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                a.append(float(r["a"])); dl.append(float(r["dlna"]))
        dl = np.array(dl)
        rows.append([os.path.basename(d), len(dl), float((dl >= 0.025 * (1 - 1e-6)).mean()), float(np.median(dl)), float(dl.max()), float(dl.min())])
    wcsv(os.path.join(out_dir, "e8_steps_3d.csv"), ["run", "steps", "frac_at_ceiling_dlna_0.025", "median_dlna", "max_dlna", "min_dlna"], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v51")
    ap.add_argument("--work", default=r"D:\cosmo-runs\analysis_v5_work")
    ap.add_argument("--root3d", default=r"C:\cosmo-runs\exp-3d")
    ap.add_argument("--only", default="sph,regime,cdef,select,calib,nmin60,rerundiag,steps")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    only = set(a.only.split(","))
    cfg3, cfg2 = d3.Cfg(n_boot=a.n_boot), d2.Cfg(n_boot=a.n_boot)
    for name, fn in (("steps", lambda: block_steps(a.out, a.root3d)), ("regime", lambda: block_regime(a.out, a.root3d)),
                     ("rerundiag", lambda: block_rerundiag(a.out, a.work, cfg2)), ("nmin60", lambda: block_nmin60(a.out, a.work, cfg2)),
                     ("cdef", lambda: block_cdef(a.out, a.root3d, cfg3, cfg2, a.work)), ("select", lambda: block_select(a.out, a.root3d, cfg3, cfg2, a.work)),
                     ("sph", lambda: block_sph(a.out, a.root3d, cfg3)), ("calib", lambda: block_calib(a.out))):
        if name in only:
            log("block", name)
            fn()
    log("done")


if __name__ == "__main__":
    main()

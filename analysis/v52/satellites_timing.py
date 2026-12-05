#!/usr/bin/env python
r"""Round-3 (paper v5.2b) satellite re-analysis for Table 7 / Section 6.3 (action items 7 and 8).

1. Re-computes every Table 7 satellite quantity with the paper's estimator (v51lib.estimators.combined_median:
   128^3/L20 = hierarchical bootstrap, seeds with replacement then host units within seed; one box = object
   and block bootstrap, the wider) -- including the "Retained, synchronous infall" column, which
   timing_check.py had computed with a flat (seed x host) block bootstrap (es.double_ratio, units seed*1000+u).
2. Stratifies all of them by match method (ID-matched vs Lagrangian fallback), all pairs and synchronous
   infall (|d ln a_infall| <= one snapshot spacing).
3. Diagnoses the negative Spearman correlation between ln r_ret and dt = t_inf(WDM) - t_inf(CDM):
   tie handling, per stratum, sign-split, decomposition of ln r_ret into its a = 1 and pre-infall parts,
   partial correlations, orbital phase (host-centric radius at a = 1), cluster-aware bootstrap intervals.

Pairs are exactly those of d3.sub_same_objects (Section 6.3, pre-infall FoF window); the per-pair arrays are
cached in <out>/pairs.npz. Read-only on the run directories.

    python satellites_timing.py [--root C:\cosmo-runs\exp-3d] [--out C:\cosmo-runs\analysis_v52\satellites_timing] [--reload]

Round 4 (referee R4, verifier D11):
 - pooled-over-M_hm bootstraps are clustered on the PHYSICAL CDM host, (seed, CDM host group index), which is
   shared across the three WDM models, instead of the per-model unit + 10^6 M_hm; the CDM host of each pair is
   read from the CDM catalogue (b_host of the CDM satellite branch) and cached in <out>/hosts.npz;
 - the permutation test is host-level: whole host blocks of dt are permuted among hosts of equal pair count
   within each seed (perm_p_host); the within-seed pair permutation is kept as perm_p_within_seed for reference,
   and a two-sided hierarchical-bootstrap p (2 min(P(rho<=0), P(rho>=0))) is added;
 - per-seed breakdown and leave-one-seed-out medians of the 128^3 retained fraction (seed-45 single-pair
   outlier in the M_hm=1000 ID-matched cell);
 - the Table 7 summary ("table7": cell -> "stratum|subset|quantity") is written into this JSON, so the paper's
   audit reads Table 7 and the Section 6.3 statistics from this generator directly.
"""
import argparse, json, math, os, sys, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "v51"))
sys.path.insert(0, os.path.join(HERE, "..", "v3d"))
from v51lib import d3, estimators as es  # noqa: E402
from v3dlib import io as io3, core as c3, match as mt3  # noqa: E402

OM, OL, H = 0.3, 0.7, 0.7
T_H = 9.7779 / H
DLNA_SNAP = math.log(10) / 31
TAB7_Q = ["excl_pre_over_incl_pre", "excl_pre_over_fof_pre", "excl_a1_over_excl_pre"]
EXTRA_Q = ["shift_excl_pre", "shift_excl_a1", "shift_fof_pre", "shift_excl", "excl_over_fof_pre"]
N_BOOT = 2000


def t_of_a(a):
    a = np.asarray(a, float)
    return 2 / (3 * math.sqrt(OL)) * np.arcsinh(np.sqrt(OL / OM) * a ** 1.5) * T_H


# ----------------------------------------------------------------------------- extraction
def suite(root, tag):
    names = {"L20": [(f"cdm_s{s}", f"{m}_s{s}", s) for s in range(42, 47) for m in ("wdm300", "wdm1000", "wdm3000")],
             "L40": [("cdm_L40", f"{m}_L40", 42) for m in ("wdm300", "wdm1000", "wdm3000")]}[tag]
    cache = {}
    for cn, wn, seed in names:
        if cn not in cache:
            cache = {cn: io3.load(os.path.join(root, cn, "finder"), cn)}
        yield seed, cache[cn], io3.load(os.path.join(root, wn, "finder"), wn)


def host_radius(M, rows):
    h = M.b_host[rows]
    d = c3.min_image(M.b_pos[rows] - M.h_pos[h], M.box)
    return np.sqrt((d * d).sum(1)) / M.h_r200m[h]


def extract(root):
    cfg = d3.Cfg()
    cols = {}
    checks = []
    for tag in ("L20", "L40"):
        for seed, C, W in suite(root, tag):
            out = d3.sub_same_objects(C, W, cfg, f"sattiming|{tag}|{seed}")
            o = out["_obj"]
            wa, cb = o["w_branch"], o["c_branch"]
            n = len(wa)
            rec = dict(suite=np.full(n, tag), seed=np.full(n, seed), mhm=np.full(n, W.mhm), unit=o["units"], ids=o["ids"],
                       sub_pre=o["sub_pre"], aw=W.b_ainf[wa], ac=C.b_ainf[cb], w_branch=wa, c_branch=cb,
                       rw=host_radius(W, wa), rc=host_radius(C, cb),
                       excl_pre_w=W.b_excl_pre[wa], excl_pre_c=C.b_excl_pre[cb], nlast_w=W.b_nlast[wa], nlast_c=C.b_nlast[cb],
                       fof_pre_w=W.b_fof_pre[wa], fof_pre_c=C.b_fof_pre[cb], vpeak_w=W.b_vpeak[wa], vpeak_c=C.b_vpeak[cb])
            for q in TAB7_Q + EXTRA_Q:
                rec["lr_" + q] = o[q]
            for k, v in rec.items():
                cols.setdefault(k, []).append(np.asarray(v))
            checks.append(dict(suite=tag, seed=seed, mhm=W.mhm, n=out["n"], frac_by_ids=out["frac_by_ids"],
                               dup_cdm_partner=int(n - len(np.unique(cb))),
                               ret_all=out["excl_a1_over_excl_pre"].get("ratio")))
            print(f"  {tag} seed {seed} M_hm {W.mhm:g}: {n} pairs", flush=True)
    return {k: np.concatenate(v) for k, v in cols.items()}, checks


# ----------------------------------------------------------------------------- statistics
def avg_rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[o] = np.arange(len(x), dtype=float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    s = np.bincount(inv, weights=r)
    return (s / cnt)[inv]


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = math.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def spearman(x, y):
    return pearson(avg_rank(x), avg_rank(y))


def spearman_argsort(x, y):
    """The tie-breaking-by-order version used in timing_check.py (v5.2)."""
    rx = np.argsort(np.argsort(x)).astype(float); ry = np.argsort(np.argsort(y)).astype(float)
    return pearson(rx, ry)


def partial_spearman(x, y, z):
    """Spearman of x and y after removing the linear rank dependence on the columns of z."""
    rx, ry = avg_rank(x), avg_rank(y)
    Z = np.column_stack([np.ones(len(x))] + [avg_rank(c) for c in z])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return pearson(ex, ey)


def hier_index(seed, unit, rng, n_boot):
    """Index arrays of hierarchical (seeds, then host units within seed) bootstrap resamples."""
    seeds = np.unique(seed)
    by = {s: {u: np.where((seed == s) & (unit == u))[0] for u in np.unique(unit[seed == s])} for s in seeds}
    for _ in range(n_boot):
        pick = rng.choice(seeds, len(seeds)) if len(seeds) > 1 else seeds
        idx = []
        for s in pick:
            us = list(by[s].values())
            for j in rng.integers(0, len(us), len(us)):
                idx.append(us[j])
        yield np.concatenate(idx)


def boot_stat(fn, seed, unit, n_boot=N_BOOT, key=0):
    rng = np.random.default_rng([es.BASE_SEED, 7, key])
    v = []
    for idx in hier_index(seed, unit, rng, n_boot):
        with np.errstate(all="ignore"):
            x = fn(idx)
        if np.isfinite(x):
            v.append(x)
    v = np.array(v)
    return dict(lo=float(np.percentile(v, 16)), hi=float(np.percentile(v, 84)),
                lo95=float(np.percentile(v, 2.5)), hi95=float(np.percentile(v, 97.5)),
                p_le0=float((v <= 0).mean()), p_ge0=float((v >= 0).mean()), n_boot=int(len(v)))


def perm_p_cluster(x, y, seed, unit, n_perm=4000, key=0):
    """Two-sided p of Spearman(x, y) under a cluster-aware null: whole host units' y-vectors cannot be
    shuffled when units differ in size, so we permute y among pairs WITHIN each seed (seed effects kept)
    and, separately, report a host-block sign-flip-free check (mean rank correlation over hosts)."""
    rng = np.random.default_rng([es.BASE_SEED, 11, key])
    r0 = spearman(x, y)
    cnt = 0
    groups = [np.where(seed == s)[0] for s in np.unique(seed)]
    for _ in range(n_perm):
        yp = y.copy()
        for g in groups:
            yp[g] = y[rng.permutation(g)]
        if abs(spearman(x, yp)) >= abs(r0) - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def perm_p_host(x, y, seed, host, n_perm=4000, key=0):
    """Host-level two-sided permutation p of Spearman(x, y): within each seed, the dt-vectors (y) of whole hosts
    are permuted among hosts that carry the same number of pairs, so pairs of one host stay together."""
    rng = np.random.default_rng([es.BASE_SEED, 13, key])
    r0 = spearman(x, y)
    blocks = []
    for s_ in np.unique(seed):
        hs = {}
        for h in np.unique(host[seed == s_]):
            idx = np.where((seed == s_) & (host == h))[0]
            hs.setdefault(len(idx), []).append(idx)
        blocks.extend(v for v in hs.values() if len(v) > 1)
    cnt = 0
    for _ in range(n_perm):
        yp = y.copy()
        for grp in blocks:
            order = rng.permutation(len(grp))
            for dst, src in zip(grp, order):
                yp[dst] = y[grp[src]]
        if abs(spearman(x, yp)) >= abs(r0) - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def boot_p2(b):
    return float(min(1.0, 2 * min(b["p_le0"], b["p_ge0"])))


def cm(lr, seed, unit, sub=None):
    """Table 7 estimator: combined_median with one group per seed (units = host units)."""
    g = []
    for s in np.unique(seed):
        k = seed == s
        g.append((lr[k], unit[k], sub[k] if sub is not None else None))
    r = es.combined_median(g, None, N_BOOT)
    keep = ("n", "n_seeds", "status", "ratio", "lo", "hi", "lo95", "hi95", "gmean", "gmean_lo", "gmean_hi", "frac_tie",
            "bootstrap", "n_clusters", "cluster_sign_p", "cluster_wilcoxon_p", "sign_test_p", "wilcoxon_p", "per_seed", "n_per_seed")
    return {k: r.get(k) for k in keep}


def flat_old(lr, seed, unit):
    """The timing_check.py (v5.2) estimator: es.double_ratio with units = seed*1000 + host unit."""
    one = np.ones(len(lr))
    r = es.double_ratio(np.exp(lr), one, one, one, None, N_BOOT, seed * 1000 + unit)
    return {k: r.get(k) for k in ("n", "status", "ratio", "lo", "hi", "gmean", "gmean_lo", "gmean_hi")}


def timing_stats(aw, ac):
    dsnap = np.log(aw / ac) / DLNA_SNAP
    dt = t_of_a(aw) - t_of_a(ac)
    n = len(aw)
    if n == 0:
        return dict(n=0)
    return dict(n=n, frac_same_snap=float((np.abs(dsnap) < 0.5).mean()), frac_within_1_snap=float((np.abs(dsnap) <= 1 + 1e-6).mean()),
                frac_absdt_gt_1gyr=float((np.abs(dt) > 1).mean()), frac_wdm_later=float((dt > 0).mean()),
                frac_wdm_earlier=float((dt < 0).mean()), median_dt=float(np.median(dt)),
                p16_dt=float(np.percentile(dt, 16)), p84_dt=float(np.percentile(dt, 84)))


def mad(x):
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else None


def analyse(P):
    dsnap = np.log(P["aw"] / P["ac"]) / DLNA_SNAP
    dt = t_of_a(P["aw"]) - t_of_a(P["ac"])
    sync = np.abs(dsnap) <= 1 + 1e-6
    okinf = (P["aw"] > 0) & (P["ac"] > 0) & np.isfinite(P["lr_excl_a1_over_excl_pre"])
    res = dict(meta=dict(n_boot=N_BOOT, dlna_snap=DLNA_SNAP, sync_rule="|ln(a_inf,W/a_inf,C)| <= one snapshot spacing",
                         estimator="v51lib.estimators.combined_median, one group per seed, units = paired host index",
                         n_pairs_total=int(len(dt)), n_without_infall=int((~okinf).sum())), cells={})
    cells = [("L20", 300.0), ("L20", 1000.0), ("L20", 3000.0), ("L40", 300.0), ("L40", 1000.0), ("L40", 3000.0)]
    for tag, m in cells:
        base = (P["suite"] == tag) & (P["mhm"] == m) & okinf
        key = f"{tag}_{m:g}"
        cell = dict(n=int(base.sum()), n_id=int((base & P["ids"]).sum()), n_fb=int((base & ~P["ids"]).sum()),
                    n_sync=int((base & sync).sum()), n_sync_id=int((base & sync & P["ids"]).sum()),
                    n_sync_fb=int((base & sync & ~P["ids"]).sum()), strata={})
        for sname, smask in (("all", base), ("id", base & P["ids"]), ("fallback", base & ~P["ids"])):
            st = {}
            for subname, sub in (("all", smask), ("sync", smask & sync), ("async", smask & ~sync)):
                d = dict(n=int(sub.sum()))
                for q in TAB7_Q + ["shift_excl_pre", "shift_excl_a1", "shift_fof_pre"]:
                    sb = P["sub_pre"][sub] if q in ("excl_pre_over_incl_pre", "excl_pre_over_fof_pre") else None
                    d[q] = cm(P["lr_" + q][sub], P["seed"][sub], P["unit"][sub], sb)
                if subname == "all":
                    d["timing"] = timing_stats(P["aw"][sub], P["ac"][sub])
                    d["mad_ln_fof_pre_ratio"] = mad(P["lr_shift_fof_pre"][sub])
                    d["mad_ln_ret"] = mad(P["lr_excl_a1_over_excl_pre"][sub])
                    d["median_rw_over_r200m"] = float(np.median(P["rw"][sub])) if sub.any() else None
                    d["median_log10_fofpre_gm"] = float(np.median(0.5 * np.log10(P["fof_pre_w"][sub] * P["fof_pre_c"][sub]))) if sub.any() else None
                st[subname] = d
            # Spearman diagnostics on this stratum
            x, y = P["lr_excl_a1_over_excl_pre"][smask], dt[smask]
            sd, un = P["seed"][smask], P["unit"][smask]
            ho = P["c_host"][smask]
            if len(x) >= 8:
                la1, lpre, lfof = P["lr_shift_excl_a1"][smask], P["lr_shift_excl_pre"][smask], P["lr_shift_fof_pre"][smask]
                lrad = np.log(P["rw"][smask] / P["rc"][smask])
                dtd = y
                sp = dict(n=int(len(x)), n_dt_zero=int((dtd == 0).sum()),
                          rho_argsort_v52=spearman_argsort(x, y), rho=spearman(x, y),
                          rho_boot=boot_stat(lambda i: spearman(x[i], y[i]), sd, un, key=zlib.crc32((key + sname).encode())),
                          perm_p_within_seed=perm_p_cluster(x, y, sd, un, key=zlib.crc32((key + sname).encode())),
                          perm_p_host=perm_p_host(x, y, sd, ho, key=zlib.crc32((key + sname).encode())),
                          rho_excl_a1_shift_vs_dt=spearman(la1, dtd), rho_excl_pre_shift_vs_dt=spearman(lpre, dtd),
                          rho_fof_pre_shift_vs_dt=spearman(lfof, dtd),
                          rho_lnret_vs_lnradius_ratio=spearman(x, lrad), rho_dt_vs_lnradius_ratio=spearman(dtd, lrad),
                          partial_rho_given_excl_pre_shift=partial_spearman(x, y, [lpre]),
                          partial_rho_given_radius=partial_spearman(x, y, [lrad]),
                          partial_rho_given_pre_and_radius=partial_spearman(x, y, [lpre, lrad]),
                          rho_dt_nonzero=spearman(x[dtd != 0], dtd[dtd != 0]) if (dtd != 0).sum() >= 8 else None,
                          n_dt_pos=int((dtd > 0).sum()), n_dt_neg=int((dtd < 0).sum()),
                          median_lnret_dt_pos=float(np.median(x[dtd > 0])) if (dtd > 0).any() else None,
                          median_lnret_dt_zero=float(np.median(x[dtd == 0])) if (dtd == 0).any() else None,
                          median_lnret_sync=float(np.median(x[np.abs(np.log(P["aw"][smask] / P["ac"][smask])) <= DLNA_SNAP + 1e-6])),
                          median_lnret_dt_neg=float(np.median(x[dtd < 0])) if (dtd < 0).any() else None)
                sp["rho_boot_p2"] = boot_p2(sp["rho_boot"])
                st["spearman"] = sp
            # per-seed breakdown of the retained fraction and leave-one-seed-out medians (Table 7 estimator)
            if tag == "L20" and smask.sum():
                lr_, sd_, un_ = P["lr_excl_a1_over_excl_pre"][smask], P["seed"][smask], P["unit"][smask]
                pss = {}
                for s_ in np.unique(sd_):
                    v_ = lr_[sd_ == s_]
                    rest = sd_ != s_
                    loo = cm(lr_[rest], sd_[rest], un_[rest]) if rest.sum() >= 10 else dict(status="suppressed: n < 10")
                    pss[str(int(s_))] = dict(n=int(len(v_)), median_ratio=float(np.exp(np.median(v_))),
                                             max_ratio=float(np.exp(v_.max())), loo_ratio=loo.get("ratio"),
                                             loo_lo=loo.get("lo"), loo_hi=loo.get("hi"), loo_status=loo.get("status"))
                st["retained_per_seed"] = pss
            cell["strata"][sname] = st
        res["cells"][key] = cell
    # pooled over M_hm within a suite (more pairs for the correlation diagnosis)
    for tag in ("L20", "L40"):
        for sname, sm in (("all", np.ones(len(dt), bool)), ("id", P["ids"]), ("fallback", ~P["ids"])):
            k = (P["suite"] == tag) & okinf & sm
            x, y = P["lr_excl_a1_over_excl_pre"][k], dt[k]
            # round 4: cluster on the physical CDM host (shared across the M_hm models of one seed), not per model
            cl = P["c_host"][k]
            cl_old = P["unit"][k] + 10 ** 6 * (P["mhm"][k] / 100).astype(int)
            lpre, lrad = P["lr_shift_excl_pre"][k], np.log(P["rw"][k] / P["rc"][k])
            res.setdefault("pooled", {})[f"{tag}_{sname}"] = dict(
                n=int(k.sum()), rho=spearman(x, y), rho_argsort_v52=spearman_argsort(x, y),
                rho_boot=boot_stat(lambda i: spearman(x[i], y[i]), P["seed"][k], cl, key=zlib.crc32((tag + sname).encode())),
                rho_excl_a1_shift_vs_dt=spearman(P["lr_shift_excl_a1"][k], y), rho_excl_pre_shift_vs_dt=spearman(lpre, y),
                rho_fof_pre_shift_vs_dt=spearman(P["lr_shift_fof_pre"][k], y),
                rho_lnret_vs_lnradius_ratio=spearman(x, lrad), rho_dt_vs_lnradius_ratio=spearman(y, lrad),
                partial_rho_given_excl_pre_shift=partial_spearman(x, y, [lpre]),
                partial_rho_given_radius=partial_spearman(x, y, [lrad]),
                partial_rho_given_pre_and_radius=partial_spearman(x, y, [lpre, lrad]),
                rho_dt_nonzero=spearman(x[y != 0], y[y != 0]))
            la1 = P["lr_shift_excl_a1"][k]
            pr = res["pooled"][f"{tag}_{sname}"]
            pr["partial_rho_given_excl_pre_shift_boot"] = boot_stat(lambda i: partial_spearman(x[i], y[i], [lpre[i]]), P["seed"][k], cl,
                                                                    key=zlib.crc32((tag + sname + "partial").encode()))
            pr["rho_excl_a1_shift_vs_dt_boot"] = boot_stat(lambda i: spearman(la1[i], y[i]), P["seed"][k], cl,
                                                           key=zlib.crc32((tag + sname + "a1").encode()))
            pr["rho_excl_pre_shift_vs_dt_boot"] = boot_stat(lambda i: spearman(lpre[i], y[i]), P["seed"][k], cl,
                                                            key=zlib.crc32((tag + sname + "pre").encode()))
            pr["partial_rho_given_excl_pre_shift_boot_v52b_per_model_units"] = boot_stat(
                lambda i: partial_spearman(x[i], y[i], [lpre[i]]), P["seed"][k], cl_old, key=zlib.crc32((tag + sname + "partial").encode()))
            pr["n_host_clusters"] = int(len(set(zip(P["seed"][k].tolist(), cl.tolist()))))
            pr["n_model_unit_clusters_v52b"] = int(len(set(zip(P["seed"][k].tolist(), cl_old.tolist()))))
            pr["rho_boot_p2"] = boot_p2(pr["rho_boot"])
            pr["partial_rho_boot_p2"] = boot_p2(pr["partial_rho_given_excl_pre_shift_boot"])
            pr["perm_p_host"] = perm_p_host(x, y, P["seed"][k], cl, key=zlib.crc32((tag + sname + "host").encode()))
    # decomposition of ln r_ret = ln(excl_a1 W/C) - ln(excl_pre W/C) by match method and infall order
    later = P["aw"] > P["ac"]
    for tag in ("L20", "L40"):
        for sname, sm in (("id", P["ids"]), ("fallback", ~P["ids"])):
            for an, am in (("sync", sync), ("async_wdm_later", ~sync & later), ("async_wdm_earlier", ~sync & ~later)):
                k = (P["suite"] == tag) & okinf & sm & am
                if k.sum() == 0:
                    continue
                g = lambda q: float(np.exp(P["lr_" + q][k].mean()))
                res.setdefault("decomposition", {})[f"{tag}_{sname}_{an}"] = dict(
                    n=int(k.sum()), gmean_shift_fof_pre=g("shift_fof_pre"), gmean_shift_excl_pre=g("shift_excl_pre"),
                    gmean_shift_excl_a1=g("shift_excl_a1"), gmean_retention=g("excl_a1_over_excl_pre"),
                    median_shift_fof_pre=float(np.exp(np.median(P["lr_shift_fof_pre"][k]))),
                    median_retention=float(np.exp(np.median(P["lr_excl_a1_over_excl_pre"][k]))))
    return res


def old_vs_new(P):
    """Retained, synchronous infall: the v5.2 flat estimator against the Table 7 hierarchical estimator."""
    dsnap = np.log(P["aw"] / P["ac"]) / DLNA_SNAP
    sync = np.abs(dsnap) <= 1 + 1e-6
    okinf = (P["aw"] > 0) & (P["ac"] > 0) & np.isfinite(P["lr_excl_a1_over_excl_pre"])
    out = {}
    for tag in ("L20", "L40"):
        for m in (300.0, 1000.0, 3000.0):
            base = (P["suite"] == tag) & (P["mhm"] == m) & okinf
            row = {}
            for sname, k in (("all", base), ("sync", base & sync), ("sync_id", base & sync & P["ids"])):
                lr, sd, un = P["lr_excl_a1_over_excl_pre"][k], P["seed"][k], P["unit"][k]
                row[sname] = dict(old_flat=flat_old(lr, sd, un), new_hier=cm(lr, sd, un))
            out[f"{tag}_{m:g}"] = row
    return out


def add_hosts(P, root, out):
    """CDM host group index of each pair's CDM satellite branch (cached in <out>/hosts.npz)."""
    cache = os.path.join(out, "hosts.npz")
    if os.path.isfile(cache):
        h = np.load(cache)["c_host"]
        if len(h) == len(P["c_branch"]):
            P["c_host"] = h
            return
    h = np.full(len(P["c_branch"]), -1, np.int64)
    for tag, cn, sd in (("L40", "cdm_L40", 42),) + tuple(("L20", f"cdm_s{s_}", s_) for s_ in range(42, 47)):
        k = (P["suite"] == tag) & (P["seed"] == sd)
        if not k.any():
            continue
        C = io3.load(os.path.join(root, cn, "finder"), cn)
        h[k] = C.b_host[P["c_branch"][k]]
    assert (h >= 0).all(), "unresolved CDM host"
    np.savez_compressed(cache, c_host=h)
    P["c_host"] = h


def table7_summary(res):
    """Flat Table 7 view: cell -> 'stratum|subset|quantity' (and 'stratum|timing')."""
    out = {}
    for cell, c in res["cells"].items():
        d = dict(n=c["n"], n_id=c["n_id"], n_fallback=c["n_fb"], n_sync=c["n_sync"], n_sync_id=c["n_sync_id"], n_sync_fallback=c["n_sync_fb"])
        for sname, st in c["strata"].items():
            for subname in ("all", "sync", "async"):
                for q, v in st[subname].items():
                    if isinstance(v, dict) and "ratio" in v:
                        d[f"{sname}|{subname}|{q}"] = {k: v.get(k) for k in ("n", "ratio", "lo", "hi", "gmean", "gmean_lo", "gmean_hi", "status", "bootstrap")}
            d[f"{sname}|timing"] = st["all"].get("timing")
        out[cell] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\cosmo-runs\exp-3d")
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52\satellites_timing")
    ap.add_argument("--reload", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.out, "pairs.npz")
    if a.reload or not os.path.isfile(cache):
        P, checks = extract(a.root)
        np.savez_compressed(cache, **P)
        json.dump(checks, open(os.path.join(a.out, "extract_checks.json"), "w"), indent=1, default=float)
    P = dict(np.load(cache))
    add_hosts(P, a.root, a.out)
    res = analyse(P)
    res["table7"] = table7_summary(res)
    res["old_vs_new_sync"] = old_vs_new(P)
    res["extract_checks"] = json.load(open(os.path.join(a.out, "extract_checks.json")))
    json.dump(res, open(os.path.join(a.out, "satellites_timing.json"), "w"), indent=1, default=float)
    print("written", os.path.join(a.out, "satellites_timing.json"))


if __name__ == "__main__":
    main()

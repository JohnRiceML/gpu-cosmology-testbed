"""2D (v4 catalogues) analysis for v5.

Pair-selection rule shared with 3D (d3.py), the "FoF-window central pairs":
  * every WDM FoF group with a bound central whose central branch is tracer-matched to a CDM
    branch that is itself the bound central of its CDM group at a = 1 (v4 match_field / v3d
    field_match: most shared most-bound IDs >= 2, else Lagrangian fallback);
  * both centrals have exclusive mass > 0;
  * geometric-mean FoF mass sqrt(N_FoF,W N_FoF,C) in [max(1.06 M_hm, m_complete), 6.67 M_hm).
The double ratio of definition A to FoF is computed on exactly these pairs; the block for the
paired block bootstrap is the 10 x 10 box patch (2D) / 4^3 sub-cube (3D) of the CDM group.
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "v4"))
from v4lib import core as c4, stats as st4, matching as mt4  # noqa: E402
from . import estimators as es  # noqa: E402
from . import load2d  # noqa: E402

WINDOW = (316.9786 / 300.0, 2000.0 / 300.0)


class Cfg:
    m_complete = 160.0
    npatch = 10
    n_boot = 2000          # object / block bootstrap of per-object estimators
    n_boot_curve = 1000    # curve replicates for the universality test
    seed = 20261129
    dex = 0.15
    host_min = 1000.0
    min_ncdm_univ = 20
    window = WINDOW

    def __init__(self, **kw):
        for k, v in kw.items():
            if not hasattr(Cfg, k):
                raise KeyError(k)
            setattr(self, k, v)

    def v4(self):
        return c4.Config(m_complete=self.m_complete, npatch=self.npatch, n_boot=self.n_boot_curve, seed=self.seed, dex=self.dex,
                         host_min=self.host_min, do_fit=False)


def patch_of(M, P):
    return (np.floor(M.h_x / M.box * P).astype(np.int64) % P) * P + (np.floor(M.h_y / M.box * P).astype(np.int64) % P)


def prepare(C, W, cfg):
    """Matched arrays of one WDM model against its CDM run."""
    fpart = c4.match_field(C, W)
    iw = np.where(fpart >= 0)[0]
    ic = fpart[iw]
    ok = (W.h_mcen[iw] > 0) & (C.h_mcen[ic] > 0)
    iw, ic = iw[ok], ic[ok]
    P = dict(mhm=W.mhm, lattice=W.lattice, mp=W.mp, seed=W.seed, name_w=W.name, name_c=C.name, iw=iw, ic=ic,
             patch_c=patch_of(C, cfg.npatch), patch_w=patch_of(W, cfg.npatch), fpart=fpart)
    P["sat_c"] = load2d.satellites_a1(C)
    P["sat_w"] = load2d.satellites_a1(W)
    P["C"], P["W"] = C, W
    return P


def window_mask(fw, fc, mhm, cfg, m_complete=None):
    mc = cfg.m_complete if m_complete is None else m_complete
    g = np.sqrt(fw * fc)
    return (g >= max(cfg.window[0] * mhm, mc)) & (g < cfg.window[1] * mhm)


def field_double_ratios(P, cfg, label=""):
    """C1: per-object double ratios on the FoF-window central pairs."""
    C, W, iw, ic, mhm = P["C"], P["W"], P["iw"], P["ic"], P["mhm"]
    k = window_mask(W.h_nfof[iw], C.h_nfof[ic], mhm, cfg)
    a, b = iw[k], ic[k]
    units = P["patch_c"][b]
    rng = st4.rng_for(cfg.seed, f"dr|{label}|{mhm:g}")
    out = dict(n_pairs=int(k.sum()), selection="FoF-window central pairs", x_lo=max(cfg.window[0], cfg.m_complete / mhm), x_hi=cfg.window[1])
    sub = (W.h_incl[a] > W.h_mcen[a] * (1 + 1e-6)) | (C.h_incl[b] > C.h_mcen[b] * (1 + 1e-6))   # v5.1 hurdle: subtracted substructure in either
    out["excl_over_fof"] = es.double_ratio(W.h_mcen[a], W.h_nfof[a], C.h_mcen[b], C.h_nfof[b], rng, cfg.n_boot, units, sub=sub)
    ia = np.where(P["fpart"] >= 0)[0]
    kall = window_mask(W.h_nfof[ia], C.h_nfof[P["fpart"][ia]], mhm, cfg)
    out["frac_window_pairs_dropped_excl_le_0"] = float(1 - k.sum() / max(kall.sum(), 1))
    out["incl_over_fof"] = es.double_ratio(W.h_incl[a], W.h_nfof[a], C.h_incl[b], C.h_nfof[b], rng, cfg.n_boot, units)
    out["excl_over_incl"] = es.double_ratio(W.h_mcen[a], W.h_incl[a], C.h_mcen[b], C.h_incl[b], rng, cfg.n_boot, units)
    for d, (mw, mc) in dict(fof=(W.h_nfof, C.h_nfof), excl=(W.h_mcen, C.h_mcen), incl=(W.h_incl, C.h_incl)).items():
        out["shift_" + d] = es.shift(mw[a], mc[b], rng, cfg.n_boot, units)
    # the v4 estimator: ratio of the two window medians, each on its own window sample
    # (exclusive window selected on exclusive mass, FoF window on FoF mass, all central pairs)
    fp = P["fpart"]
    iw_all = np.where(fp >= 0)[0]
    ic_all = fp[iw_all]
    v4 = {}
    for d, (mw, mc) in dict(fof=(W.h_nfof, C.h_nfof), excl=(W.h_mcen, C.h_mcen)).items():
        mw_, mc_ = mw[iw_all], mc[ic_all]
        ok = (mw_ > 0) & (mc_ > 0)
        kk = ok & window_mask(np.where(ok, mw_, 1), np.where(ok, mc_, 1), mhm, cfg)
        v4[d] = dict(n=int(kk.sum()), median=float(np.exp(np.median(np.log(mw_[kk] / mc_[kk])))) if kk.sum() else None)
    out["v4_ratio_of_window_medians"] = dict(value=(v4["excl"]["median"] / v4["fof"]["median"]) if v4["excl"]["median"] and v4["fof"]["median"] else None,
                                             n_excl_window=v4["excl"]["n"], n_fof_window=v4["fof"]["n"])
    return out


def threshold_specs(mhm):
    """Subtraction thresholds (particles of the run) for C2.  'native' is the finder n_min = 20."""
    specs = [("native_nmin20", dict(kind="particles", thr=20.0))]
    for n in (50, 100, 200, 500):
        specs.append((f"nthr_{n}", dict(kind="particles", thr=float(n))))
    for R in (5.0, 12.5, 15.0, 50.0):         # fixed depth N_hm / n_thr = R
        specs.append((f"depth_R{R:g}", dict(kind="particles", thr=mhm / R)))
    for mu in (0.005, 0.02, 0.05):            # fixed fraction of the group's own FoF mass
        specs.append((f"mu_{mu:g}", dict(kind="mu", mu=mu)))
    return specs


def depth_tests(P, cfg, label="", sat_c=None, sat_w=None, specs=None):
    """C2: excl/FoF double ratio on the SAME FoF-window pairs with the substructure-subtraction
    threshold varied (satellites below the threshold are added back to the central)."""
    C, W, iw, ic, mhm = P["C"], P["W"], P["iw"], P["ic"], P["mhm"]
    sat_c = P["sat_c"] if sat_c is None else sat_c
    sat_w = P["sat_w"] if sat_w is None else sat_w
    k = window_mask(W.h_nfof[iw], C.h_nfof[ic], mhm, cfg)
    a, b = iw[k], ic[k]
    units = P["patch_c"][b]
    rng = st4.rng_for(cfg.seed, f"depth|{label}|{mhm:g}")
    out = {}
    for name, sp in (specs or threshold_specs(mhm)):
        if sp["kind"] == "particles":
            if sp["thr"] < 20.0 - 1e-9:
                out[name] = dict(status="threshold below the finder minimum (20 particles): not computable from catalogues", thr=sp["thr"])
                continue
            tc, tw = np.full(len(C.h_id), sp["thr"]), np.full(len(W.h_id), sp["thr"])
        else:
            tc, tw = np.maximum(sp["mu"] * C.h_nfof, 20.0), np.maximum(sp["mu"] * W.h_nfof, 20.0)
        ec = es.excl_with_threshold(C.h_mcen, sat_c[0], sat_c[1], tc)
        ew = es.excl_with_threshold(W.h_mcen, sat_w[0], sat_w[1], tw)
        sub = (C.h_incl[b] > ec[b] * (1 + 1e-6)) | (W.h_incl[a] > ew[a] * (1 + 1e-6))
        d = es.double_ratio(ew[a], W.h_nfof[a], ec[b], C.h_nfof[b], rng, cfg.n_boot, units, sub=sub)
        d.update(spec=sp, depth_N_hm_over_thr=(mhm / sp["thr"]) if sp["kind"] == "particles" else None,
                 mu_min_at_2Mhm=(sp["thr"] / (2 * mhm)) if sp["kind"] == "particles" else sp["mu"])
        out[name] = d
    # substructure fractions of the same objects
    fs = {}
    for mu in (0.002, 0.005, 0.02, 0.05):
        fc_ = es.fsub_above(C.h_nfof, sat_c[0], sat_c[1], mu)[b]
        fw_ = es.fsub_above(W.h_nfof, sat_w[0], sat_w[1], mu)[a]
        fs[f"mu_{mu:g}"] = dict(fsub_cdm_median=float(np.median(fc_)) if len(b) else None, fsub_wdm_median=float(np.median(fw_)) if len(a) else None,
                                fsub_cdm_mean=float(np.mean(fc_)) if len(b) else None, fsub_wdm_mean=float(np.mean(fw_)) if len(a) else None,
                                fsub_cdm_frac_zero=float(np.mean(fc_ == 0)) if len(b) else None, fsub_wdm_frac_zero=float(np.mean(fw_ == 0)) if len(a) else None,
                                resolved=bool(mu * 2 * mhm >= 20))
    out["fsub_window"] = fs
    # completeness cut: window lower edge raised
    cc = {}
    for mcomp in (160.0, 320.0, 640.0):
        kk = window_mask(W.h_nfof[iw], C.h_nfof[ic], mhm, cfg, mcomp)
        cc[f"m_complete_{mcomp:g}"] = es.double_ratio(W.h_mcen[iw[kk]], W.h_nfof[iw[kk]], C.h_mcen[ic[kk]], C.h_nfof[ic[kk]], rng, cfg.n_boot,
                                                       P["patch_c"][ic[kk]])
    out["completeness"] = cc
    return out


# ----------------------------------------------------------------------------- subhaloes (C3)
SUB_DEFS = {  # name: (attribute, description)
    "excl_whole": ("b_mpeak", "exclusive M_peak over the whole branch (v4 'excl')"),
    "excl_pre": ("b_mpeak_excl_pre", "exclusive M_peak before first infall"),
    "incl_v4": ("b_mpeak_incl", "v4 inclusive M_peak = max(excl whole-branch, pre-infall inclusive)"),
    "incl_pre": ("b_mpeak_incl_pure", "inclusive M_peak before first infall, no floor"),
    "a1": ("b_ma1", "exclusive bound mass at a = 1"),
}


def sub_pairs(C, W, cfg):
    """Counted-satellite pairs (v4 rule): WDM counted satellite of a paired host matched to a CDM
    branch that is a counted satellite of the partner host. Returns (iw, ip) branch rows and host
    patch of the CDM host."""
    hc, hw, _ = c4.pair_hosts(C, W, cfg.v4())
    sat_c, hrow_c = c4.counted_sats(C)
    sat_w, hrow_w = c4.counted_sats(W)
    n_pairs = len(hc)
    unit_of_c = np.full(len(C.h_id), -1, np.int64); unit_of_c[hc] = np.arange(n_pairs)
    unit_of_w = np.full(len(W.h_id), -1, np.int64); unit_of_w[hw] = np.arange(n_pairs)
    iw = np.where(sat_w & (unit_of_w[np.where(hrow_w >= 0, hrow_w, 0)] >= 0))[0]
    uw = unit_of_w[hrow_w[iw]]
    p, method, _ = mt4.match(W.b_tr[iw], W.b_mpeak[iw], C.b_tr, C.b_mpeak, C.b_surv, C.lattice, C.box)
    hp = p >= 0
    pp = np.where(hp, p, 0)
    part = hp & sat_c[pp] & (unit_of_c[np.where(hrow_c[pp] >= 0, hrow_c[pp], 0)] == uw)
    return iw[part], pp[part], uw[part], method[part]


def sub_decomposition(C, W, cfg, label=""):
    """C3: per-object shifts of matched satellites in several peak-mass conventions, and their
    double ratios, on one set of pairs (window on the whole-branch exclusive M_peak, as in v4,
    and alternatively on the pre-infall inclusive M_peak)."""
    mhm = W.mhm
    iw, ip, uw, meth = sub_pairs(C, W, cfg)
    rng = st4.rng_for(cfg.seed, f"sub|{label}|{mhm:g}")
    out = dict(n_matched_pairs=int(len(iw)), frac_by_ids=float((meth == mt4.METHOD_IDS).mean()) if len(iw) else None)
    for sel, att in (("window_on_excl_whole", "b_mpeak"), ("window_on_incl_pre", "b_mpeak_incl_pure")):
        mw, mc = getattr(W, att)[iw], getattr(C, att)[ip]
        ok = np.isfinite(mw) & np.isfinite(mc) & (mw > 0) & (mc > 0)
        g = np.sqrt(np.where(ok, mw * mc, 0))
        k = ok & (g >= max(cfg.window[0] * mhm, cfg.m_complete)) & (g < cfg.window[1] * mhm)
        # same objects for every definition: require all definitions defined
        for nm, (at, _) in SUB_DEFS.items():
            k &= np.isfinite(getattr(W, at)[iw]) & np.isfinite(getattr(C, at)[ip]) & (getattr(W, at)[iw] > 0) & (getattr(C, at)[ip] > 0)
        a, b, u = iw[k], ip[k], uw[k]
        r = dict(n=int(k.sum()), n_hosts=int(len(np.unique(u))))
        for nm, (at, desc) in SUB_DEFS.items():
            r["shift_" + nm] = es.shift(getattr(W, at)[a], getattr(C, at)[b], rng, cfg.n_boot, u)
        for num, den in (("excl_whole", "excl_pre"), ("excl_pre", "incl_pre"), ("incl_v4", "incl_pre"), ("excl_whole", "incl_pre"),
                         ("incl_pre", "a1"), ("excl_whole", "incl_v4")):
            r[f"{num}_over_{den}"] = es.double_ratio(getattr(W, SUB_DEFS[num][0])[a], getattr(W, SUB_DEFS[den][0])[a],
                                                    getattr(C, SUB_DEFS[num][0])[b], getattr(C, SUB_DEFS[den][0])[b], rng, cfg.n_boot, u)
        # how often the v4 floor binds, and post-infall peaks
        r["frac_floor_active_wdm"] = float((W.b_mpeak[a] > W.b_mpeak_incl_pure[a]).mean()) if len(a) else None
        r["frac_floor_active_cdm"] = float((C.b_mpeak[b] > C.b_mpeak_incl_pure[b]).mean()) if len(b) else None
        r["frac_peak_post_infall_wdm"] = float(W.b_peak_post_infall[a].mean()) if len(a) else None
        r["frac_peak_post_infall_cdm"] = float(C.b_peak_post_infall[b].mean()) if len(b) else None
        r["frac_swap_suspect_wdm"] = float(W.b_swap[a].mean()) if len(a) else None
        r["frac_swap_suspect_cdm"] = float(C.b_swap[b].mean()) if len(b) else None
        # objects lost for lack of a pre-infall snapshot (born satellites) in the excl_whole window
        out[sel] = r
    # v4 style: every definition on its own window (selection on that definition)
    own = {}
    for nm, (at, desc) in SUB_DEFS.items():
        mw, mc = getattr(W, at)[iw], getattr(C, at)[ip]
        ok = np.isfinite(mw) & np.isfinite(mc) & (mw > 0) & (mc > 0)
        g = np.sqrt(np.where(ok, mw * mc, 0))
        k = ok & (g >= max(cfg.window[0] * mhm, cfg.m_complete)) & (g < cfg.window[1] * mhm)
        own[nm] = es.shift(mw[k], mc[k], rng, cfg.n_boot, uw[k])
        own[nm]["definition"] = desc
    out["own_window_shifts"] = own
    mw, mc = W.b_mpeak[iw], C.b_mpeak[ip]
    g = np.sqrt(mw * mc)
    kwin = (g >= max(cfg.window[0] * mhm, cfg.m_complete)) & (g < cfg.window[1] * mhm)
    out["window_excl_whole_all"] = dict(n=int(kwin.sum()), frac_without_pre_infall_snapshot_wdm=float(np.isnan(W.b_mpeak_incl_pure[iw][kwin]).mean()) if kwin.any() else None,
                                        frac_without_pre_infall_snapshot_cdm=float(np.isnan(C.b_mpeak_incl_pure[ip][kwin]).mean()) if kwin.any() else None,
                                        shift_excl_whole=es.shift(mw[kwin], mc[kwin], rng, cfg.n_boot, uw[kwin]))
    return out


# ----------------------------------------------------------------------------- curves for C5
def curves_field(P, cfg, defs=("fof", "excl", "incl", "excl_partner", "fof_partner")):
    """Binned WDM/CDM ratios on the global x grid with bootstrap replicates made from the shared
    box-patch multiplicities (identical for every model of a seed: label 'patch|v5')."""
    C, W, mhm = P["C"], P["W"], P["mhm"]
    edges = c4.xgrid(cfg.v4())
    xc = np.sqrt(edges[:-1] * edges[1:])
    valid = edges[:-1] * mhm >= cfg.m_complete * (1 - 1e-9)
    NP = cfg.npatch ** 2
    wts = st4.boot_weights(st4.rng_for(cfg.seed, "patch|v5"), NP, cfg.n_boot_curve)
    fp = P["fpart"]
    has = fp >= 0
    fc = np.where(has, fp, 0)
    base = dict(fof=(C.h_nfof, W.h_nfof), excl=(C.h_mcen, W.h_mcen), incl=(C.h_incl, W.h_incl))
    out = {}
    for d in defs:
        b = d.replace("_partner", "")
        mc, mw = base[b]
        mwd = np.where(has, mc[fc], mw) if d.endswith("_partner") else mw
        cu = c4.unit_hist(mc / mhm, P["patch_c"], NP, edges)
        wu = c4.unit_hist(mwd / mhm, P["patch_w"], NP, edges)
        r0, e, rb = st4.boot_ratio(cu, wu, wts)
        q, qb = st4.boot_quantiles(xc[valid], cu[:, valid], wu[:, valid], wts)
        out[d] = dict(x=xc, y=r0, yb=rb, err=e, n_cdm=cu.sum(0), valid=valid, M50=q[0.5], M50_boot=qb[:, 1], M20=q[0.2], M80=q[0.8])
    return out


def curves_sub(C, W, P, cfg, defs=("excl", "incl", "excl_partner", "incl_partner")):
    """Same for counted satellites of paired hosts (v4 sub_all), counts aggregated to the box
    patch of the CDM host so that the replicates are shared between models."""
    mhm = W.mhm
    v4c = cfg.v4()
    hc, hw, _ = c4.pair_hosts(C, W, v4c)
    sat_c, hrow_c = c4.counted_sats(C)
    sat_w, hrow_w = c4.counted_sats(W)
    n_pairs = len(hc)
    unit_of_c = np.full(len(C.h_id), -1, np.int64); unit_of_c[hc] = np.arange(n_pairs)
    unit_of_w = np.full(len(W.h_id), -1, np.int64); unit_of_w[hw] = np.arange(n_pairs)
    ic = np.where(sat_c & (unit_of_c[np.where(hrow_c >= 0, hrow_c, 0)] >= 0))[0]
    iw = np.where(sat_w & (unit_of_w[np.where(hrow_w >= 0, hrow_w, 0)] >= 0))[0]
    patch_unit = P["patch_c"][hc]
    pc_, pw_ = patch_unit[unit_of_c[hrow_c[ic]]], patch_unit[unit_of_w[hrow_w[iw]]]
    p, _, _ = mt4.match(W.b_tr[iw], W.b_mpeak[iw], C.b_tr, C.b_mpeak, C.b_surv, C.lattice, C.box)
    hp = p >= 0
    pp = np.where(hp, p, 0)
    edges = c4.xgrid(v4c)
    xc = np.sqrt(edges[:-1] * edges[1:])
    valid = edges[:-1] * mhm >= cfg.m_complete * (1 - 1e-9)
    NP = cfg.npatch ** 2
    wts = st4.boot_weights(st4.rng_for(cfg.seed, "patch|v5"), NP, cfg.n_boot_curve)
    base = dict(excl=(C.b_mpeak, W.b_mpeak), incl=(C.b_mpeak_incl, W.b_mpeak_incl))
    out = {}
    for d in defs:
        b = d.replace("_partner", "")
        mc, mw = base[b]
        mwd = np.where(hp, mc[pp], mw[iw]) if d.endswith("_partner") else mw[iw]
        cu = c4.unit_hist(mc[ic] / mhm, pc_, NP, edges)
        wu = c4.unit_hist(mwd / mhm, pw_, NP, edges)
        r0, e, rb = st4.boot_ratio(cu, wu, wts)
        q, qb = st4.boot_quantiles(xc[valid], cu[:, valid], wu[:, valid], wts)
        out[d] = dict(x=xc, y=r0, yb=rb, err=e, n_cdm=cu.sum(0), valid=valid, M50=q[0.5], M50_boot=qb[:, 1], M20=q[0.2], M80=q[0.8])
    return out


def universality_tests(curves_by_model, cfg, x_max, x_min=0.0):
    """curves_by_model: {M_hm: curve dict of one (sample, def)}. GLS collapse + drift and an M50
    drift test with the paired bootstrap. v5.1: optional lower cut x_min in M/M_hm (bins with
    centre below it are excluded, e.g. to remove the spurious-fragment regime)."""
    keys = sorted(curves_by_model, key=float)
    cl = []
    for k in keys:
        c = curves_by_model[k]
        use = c["valid"] & (c["n_cdm"] >= cfg.min_ncdm_univ) & (c["x"] <= x_max * 1.0001) & (c["x"] >= x_min * 0.9999) & np.isfinite(c["y"])
        cl.append(dict(y=np.where(np.isfinite(c["y"]), c["y"], 0.0), yb=c["yb"], use=use))
    t = np.log10(np.array([float(k) for k in keys]))
    out = es.gls_universality(cl, t)
    out["models"] = keys
    # M50 drift in ln M50 vs log10 M_hm; replicates paired by construction
    m50 = []
    for k in keys:
        q = curves_by_model[k]["M50"]
        ok, why = es.gate_quantile(q)
        m50.append((k, q.get("best"), ok, why))
    good = [(k, b) for k, b, ok, _ in m50 if ok]
    dd = dict(per_model={k: dict(best=b, publishable=ok, reason=why) for k, b, ok, why in m50})
    if len(good) >= 2:
        kk = [k for k, _ in good]
        tt = np.log10(np.array([float(k) for k in kk]))
        yy = np.log(np.array([b for _, b in good]))
        B = np.stack([np.log(curves_by_model[k]["M50_boot"]) for k in kk], 1)
        B = B[np.all(np.isfinite(B), 1)]
        tcen = tt - tt.mean()
        s0 = float((tcen * (yy - yy.mean())).sum() / (tcen ** 2).sum())
        sb = ((B - B.mean(1, keepdims=True)) * tcen).sum(1) / (tcen ** 2).sum()
        sd = float(np.std(sb, ddof=1)) if len(sb) > 10 else None
        dd.update(models=kk, slope_dlnM50_dlog10Mhm=s0, sd=sd, z=(s0 / sd) if sd else None, p=(2 * es.norm_sf(abs(s0 / sd))) if sd else None,
                  n_boot_complete=int(len(B)))
    out["M50_drift"] = dd
    return out

"""One WDM run against its same-seed CDM run (3D): samples, mass definitions, per-object shifts,
window count ratios at own vs partner mass, suppression curves, isotonic quantiles and fits.

Samples
  field  every FoF group at a = 1; bootstrap unit = one of npatch^3 sub-cubes of the box (CDM and
         WDM share phases, so a sub-cube is a matched pair of volumes);
  sub    surviving satellites at a = 1 inside R200m of a host pair (CDM n_fof >= host_min, paired
         with a WDM group by mutual-best shared particles); bootstrap unit = host pair.

Mass definitions (particles of the run, then / M_hm)
  field: fof = FoF particle number; m200c = M200c about the potential minimum (all particles);
         excl = exclusive bound mass of the central; incl = bound mass of central + satellites.
  sub:   excl = exclusive M_peak over the whole branch (the 2D v4 convention);
         excl_pre = exclusive M_peak before first infall; incl = inclusive M_peak before first infall;
         fof, m200c = FoF / M200c M_peak of the branch's own group while it was a central (pre-infall);
         excl_a1 = exclusive bound mass at a = 1 (no peak).
  *_partner: WDM object counted at the mass of its matched CDM partner (unmatched keep their own).

Matching
  field: central <-> central by most-bound tracers (match.py); the CDM partner branch must be the
         central of its group at a = 1. Cross-checked against mutual-best shared-particle pairing.
  sub:   WDM satellite branch -> CDM branch by tracers (survivors first); the per-object sample
         keeps pairs whose partner is a counted satellite of the paired host.
"""
import math, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "v4"))
from v4lib import stats as st  # noqa: E402
from v4lib.core import per_object, _median_ratio, unit_hist, xgrid, fit_one  # noqa: E402
from . import match as mt  # noqa: E402
from . import tf  # noqa: E402

FIELD_DEFS = ("fof", "m200c", "excl", "incl")
SUB_DEFS = ("excl", "excl_pre", "incl", "fof", "m200c", "excl_a1")
FIT = {"field": ("fof", "m200c", "excl", "incl", "excl_partner"), "sub": ("excl", "incl", "excl_partner", "incl_partner")}


class Config:
    dex = 0.15
    m_complete = 160.0
    host_min = 1000.0       # CDM n_fof of a host pair, in 128^3 particle masses (scaled by (n/128)^3)
    npatch = 4
    n_boot = 1000
    n_boot_fit = 50
    do_fit = True
    seed = 20261129
    window = (316.9786 / 300.0, 2000.0 / 300.0)
    x_fit_max = 100.0
    omega_b = 0.045

    def __init__(self, **kw):
        for k, v in kw.items():
            if not hasattr(Config, k):
                raise KeyError(k)
            setattr(self, k, v)

    def as_dict(self):
        return {k: getattr(self, k) for k in dir(Config) if not k.startswith("_") and not callable(getattr(self, k))}


def _f(x):
    x = float(x)
    return x if math.isfinite(x) else None


def _nan(a):
    return [_f(v) for v in np.asarray(a, float)]


def min_image(d, box):
    return (d + box / 2) % box - box / 2


def field_match(C, W):
    """CDM group row per WDM group (-1 unmatched): central <-> central via tracers."""
    out = np.full(len(W.h_nfof), -1, np.int64)
    have = np.where(W.h_central >= 0)[0]
    if len(have) == 0:
        return out, {}
    wb = W.s_branch[W.h_central[have]]
    ok0 = wb >= 0
    have, wb = have[ok0], wb[ok0]
    p, method, _ = mt.match(W.b_tr[wb], W.b_mpeak[wb], C.b_tr, C.b_mpeak, C.b_surv, C.n_side, C.box)
    pp = np.maximum(p, 0)
    ok = (p >= 0) & C.b_surv[pp] & C.b_is_central_a1[pp]
    out[have[ok]] = C.b_host[pp[ok]]
    info = dict(n_wdm_with_central=int(len(have)), frac_matched=float(ok.mean()) if len(ok) else None,
                frac_by_ids=float((method[ok] == mt.METHOD_IDS).mean()) if ok.any() else None)
    return out, info


def counted_sats(M, unit_of_group):
    """Rows of branches that are counted satellites: surviving at a = 1, not the central, host
    group has a unit (paired), inside R200m of the host centre."""
    surv = M.b_surv & (M.b_end_snap == M.b_end_snap.max())
    h = np.where(M.b_host >= 0, M.b_host, 0)
    ok = surv & ~M.b_is_central_a1 & (M.b_host >= 0) & (unit_of_group[h] >= 0)
    d = min_image(M.b_pos - M.h_pos[h], M.box)
    ok &= np.sqrt((d * d).sum(1)) <= M.h_r200m[h]
    return np.where(ok)[0]


def sub_mass(M, d):
    return {"excl": M.b_mpeak, "excl_pre": M.b_excl_pre, "incl": M.b_incl_pre, "fof": M.b_fof_pre,
            "m200c": M.b_m200c_pre, "excl_a1": M.b_nlast}[d]


def field_mass(M, d):
    return {"fof": M.h_nfof, "m200c": M.h_m200c, "excl": M.h_excl, "incl": M.h_incl}[d]


def paired_diff(lr_a, lr_b, rng, nb=500):
    """Median ln-ratio difference (a - b) over the same objects with a bootstrap error; returned
    as the ratio exp(median a - median b)."""
    lr_a, lr_b = np.asarray(lr_a, float), np.asarray(lr_b, float)
    ok = np.isfinite(lr_a) & np.isfinite(lr_b)
    lr_a, lr_b = lr_a[ok], lr_b[ok]
    if len(lr_a) < 5:
        return dict(n=int(len(lr_a)), ratio=None)
    idx = rng.integers(0, len(lr_a), size=(nb, len(lr_a)))
    bd = np.median(lr_a[idx], 1) - np.median(lr_b[idx], 1)
    d0 = np.median(lr_a) - np.median(lr_b)
    return dict(n=int(len(lr_a)), ratio=float(np.exp(d0)), err=float(np.std(bd, ddof=1) * np.exp(d0)),
                lo=float(np.exp(np.percentile(bd, 16))), hi=float(np.exp(np.percentile(bd, 84))))


def analyse_pair(C, W, cfg):
    mhm = W.mhm
    edges = xgrid(cfg)
    xc = np.sqrt(edges[:-1] * edges[1:])
    valid = edges[:-1] * mhm >= cfg.m_complete * (1 - 1e-9)
    kpk = tf.k_peak(W, cfg.omega_b)
    res = dict(run_cdm=C.name, run_wdm=W.name, M_hm=mhm, particle_mass=W.mp, M_hm_mass=mhm * W.mp, n_side=W.n_side, box=W.box, seed=W.seed,
               k_hm=tf.k_hm(W), k_peak=kpk, m_lim_wang_white_particles=tf.m_lim_particles(W, kpk), m_complete=cfg.m_complete,
               x_complete=cfg.m_complete / mhm, n_groups=dict(cdm=int(len(C.h_nfof)), wdm=int(len(W.h_nfof))),
               frac_groups_without_central=dict(cdm=float((C.h_central < 0).mean()), wdm=float((W.h_central < 0).mean())))
    counts = {}
    rng_o = st.rng_for(cfg.seed, "objects")

    # ------------------------------------------------------------------ field
    P = cfg.npatch
    patch = lambda M: (np.floor(M.h_pos / M.box * P).astype(np.int64) % P) @ np.array([1, P, P * P])
    pc, pw = patch(C), patch(W)
    wts_f = st.boot_weights(st.rng_for(cfg.seed, f"patch3|{P}"), P ** 3, cfg.n_boot)
    fpart, finfo = field_match(C, W)
    has = fpart >= 0
    fc = np.maximum(fpart, 0)
    # cross-check with shared-particle pairing of groups
    sc, gc_ = C.maps()
    sw, gw_ = W.maps()
    ppart, pfrac = mt.pair_groups_by_particles(gw_, gc_, len(W.h_nfof), len(C.h_nfof))
    big = W.h_nfof >= cfg.m_complete
    finfo.update(n_wdm_ge_complete=int(big.sum()), frac_matched_ge_complete=float(has[big].mean()) if big.any() else None,
                 frac_particle_paired_ge_complete=float((ppart[big] >= 0).mean()) if big.any() else None,
                 agree_tracer_vs_particle_ge_complete=float((fpart[big & has] == ppart[big & has]).mean()) if (big & has).any() else None)
    res["field_matching"] = finfo
    res["per_object"] = {"field": {}}
    for d in FIELD_DEFS:
        mc, mw = field_mass(C, d), field_mass(W, d)
        counts[("field", d)] = (mc / mhm, pc, mw / mhm, pw, P ** 3, wts_f)
        counts[("field", d + "_partner")] = (mc / mhm, pc, np.where(has, mc[fc], mw) / mhm, pw, P ** 3, wts_f)
        res["per_object"]["field"][d] = per_object(mw[has], mc[fc[has]], mhm, cfg, rng_o, cfg.m_complete)
    # the same objects (selected in FoF mass) in every definition, and the shift relative to FoF
    g = np.sqrt(W.h_nfof[has] * C.h_nfof[fc[has]])
    kw = (g >= max(cfg.window[0] * mhm, cfg.m_complete)) & (g < cfg.window[1] * mhm)
    lr = {d: np.log(np.maximum(field_mass(W, d)[has], 1e-9) / np.maximum(field_mass(C, d)[fc[has]], 1e-9))[kw] for d in FIELD_DEFS}
    okall = np.all([(field_mass(W, d)[has][kw] > 0) & (field_mass(C, d)[fc[has]][kw] > 0) for d in FIELD_DEFS], 0)
    res["per_object"]["field_same_objects_fof_window"] = {
        "n": int(okall.sum()),
        **{d: _median_ratio(lr[d][okall], rng_o) for d in FIELD_DEFS},
        **{f"{d}_over_fof": paired_diff(lr[d][okall], lr["fof"][okall], rng_o) for d in ("m200c", "excl", "incl")}}

    # ------------------------------------------------------------------ hosts and subhaloes
    host_min = cfg.host_min * (C.n_side / 128.0) ** 3 * (20.0 / C.box) ** 3   # fixed in 128^3/L20 particle masses (v5: box factor for L40)
    res["host_min_particles"] = host_min
    sel = np.where(C.h_nfof >= host_min)[0]
    sel = sel[np.argsort(-C.h_nfof[sel], kind="stable")]
    hp, hfrac = mt.pair_groups_by_particles(gc_, gw_, len(C.h_nfof), len(W.h_nfof))
    hc = sel[hp[sel] >= 0]
    hw = hp[hc]
    n_pairs = len(hc)
    unit_c = np.full(len(C.h_nfof), -1, np.int64); unit_c[hc] = np.arange(n_pairs)
    unit_w = np.full(len(W.h_nfof), -1, np.int64); unit_w[hw] = np.arange(n_pairs)
    res["pairing"] = dict(n_cdm_hosts=int(len(sel)), n_paired=int(n_pairs), frac_paired=float(n_pairs / max(len(sel), 1)),
                          median_shared_frac=float(np.median(hfrac[hc])) if n_pairs else None,
                          host_mass_ratio_sum=float(W.h_nfof[hw].sum() / max(C.h_nfof[hc].sum(), 1)) if n_pairs else None,
                          median_host_over_mhm=float(np.median(C.h_nfof[hc]) / mhm) if n_pairs else None)
    ic, iw = counted_sats(C, unit_c), counted_sats(W, unit_w)
    uc, uw = unit_c[C.b_host[ic]], unit_w[W.b_host[iw]]
    wts_s = st.boot_weights(st.rng_for(cfg.seed, f"hosts3|{n_pairs}"), n_pairs, cfg.n_boot)
    p, method, _ = mt.match(W.b_tr[iw], W.b_mpeak[iw], C.b_tr, C.b_mpeak, C.b_surv, C.n_side, C.box)
    hpm = p >= 0
    pp = np.maximum(p, 0)
    c_counted_unit = np.full(len(C.b_id), -1, np.int64); c_counted_unit[ic] = uc
    part_counted = hpm & (c_counted_unit[pp] == uw)
    kbig = W.b_mpeak[iw] >= cfg.m_complete
    res["sub_matching"] = dict(n_wdm_sats=int(len(iw)), n_cdm_sats=int(len(ic)), n_wdm_ge_complete=int(kbig.sum()),
                               frac_matched=float(hpm[kbig].mean()) if kbig.any() else None,
                               frac_by_ids=float((method[kbig] == mt.METHOD_IDS).mean()) if kbig.any() else None,
                               frac_partner_counted_sat=float(part_counted[kbig].mean()) if kbig.any() else None,
                               frac_partner_disrupted=float((hpm & ~C.b_surv[pp])[kbig].mean()) if kbig.any() else None)
    res["per_object"]["sub"] = {"n_pairs": int(part_counted.sum())}
    for d in SUB_DEFS:
        mc, mw = sub_mass(C, d), sub_mass(W, d)
        okc, okw = mc[ic] > 0, mw[iw] > 0
        counts[("sub", d)] = (mc[ic][okc] / mhm, uc[okc], mw[iw][okw] / mhm, uw[okw], n_pairs, wts_s)
        mpart = np.where(hpm & (mc[pp] > 0), mc[pp], mw[iw])
        okp = mpart > 0
        counts[("sub", d + "_partner")] = (mc[ic][okc] / mhm, uc[okc], mpart[okp] / mhm, uw[okp], n_pairs, wts_s)
        k = part_counted
        res["per_object"]["sub"][d] = per_object(mw[iw][k], mc[pp][k], mhm, cfg, rng_o, cfg.m_complete)
    # vpeak and the same-object comparison for satellites (window in exclusive M_peak)
    k = part_counted
    gs = np.sqrt(W.b_mpeak[iw][k] * C.b_mpeak[pp][k])
    ks = (gs >= max(cfg.window[0] * mhm, cfg.m_complete)) & (gs < cfg.window[1] * mhm)
    res["per_object"]["sub"]["vpeak_window"] = _median_ratio(np.log(W.b_vpeak[iw][k][ks] / C.b_vpeak[pp][k][ks]), rng_o)
    lrs = {d: np.log(np.maximum(sub_mass(W, d)[iw][k], 1e-9) / np.maximum(sub_mass(C, d)[pp][k], 1e-9))[ks] for d in ("excl", "fof", "incl")}
    oks = np.all([(sub_mass(W, d)[iw][k][ks] > 0) & (sub_mass(C, d)[pp][k][ks] > 0) for d in ("excl", "fof", "incl")], 0)
    res["per_object"]["sub_same_objects_excl_window"] = {"n": int(oks.sum()), **{d: _median_ratio(lrs[d][oks], rng_o) for d in lrs},
                                                         "excl_over_fof": paired_diff(lrs["excl"][oks], lrs["fof"][oks], rng_o)}

    # ------------------------------------------------------------------ curves, quantiles, window, fits
    res["curves"], res["quantiles"], res["window"], res["fit"] = {}, {}, {}, {}
    for (sname, d), (xv_c, un_c, xv_w, un_w, nu, wts) in counts.items():
        if nu == 0:
            continue
        cu, wu = unit_hist(xv_c, un_c, nu, edges), unit_hist(xv_w, un_w, nu, edges)
        cu_v, wu_v = cu[:, valid], wu[:, valid]
        r, e, _ = st.boot_ratio(cu_v, wu_v, wts)
        n_c, n_w = cu_v.sum(0), wu_v.sum(0)
        res["curves"].setdefault(sname, {})[d] = dict(x=xc[valid].tolist(), x_lo=edges[:-1][valid].tolist(), x_hi=edges[1:][valid].tolist(),
                                                     n_cdm=n_c.tolist(), n_wdm=n_w.tolist(), ratio=_nan(r), err=_nan(e))
        q, _ = st.boot_quantiles(xc[valid], cu_v, wu_v, wts)
        res["quantiles"].setdefault(sname, {})[d] = {f"M{int(round(l * 100))}": dict(v) for l, v in q.items()}
        w_lo = max(cfg.window[0], cfg.m_complete / mhm)
        if w_lo < cfg.window[1]:
            we = np.array([w_lo, cfg.window[1]])
            cw_, ww_ = unit_hist(xv_c, un_c, nu, we), unit_hist(xv_w, un_w, nu, we)
            if cw_.sum() > 0:
                rw, ew, _ = st.boot_ratio(cw_, ww_, wts)
                res["window"].setdefault(sname, {})[d] = dict(ratio=_f(rw[0]), err=_f(ew[0]), n_cdm=float(cw_.sum()), n_wdm=float(ww_.sum()),
                                                             x_lo=float(w_lo), x_hi=float(cfg.window[1]), truncated_at_completeness=bool(w_lo > cfg.window[0]))
        if cfg.do_fit and d in FIT.get(sname, ()):
            fr = fit_one(edges[:-1][valid], edges[1:][valid], n_c, n_w, (wts @ cu_v)[: cfg.n_boot_fit], (wts @ wu_v)[: cfg.n_boot_fit], cfg)
            fix_fit_radius_3d(fr)
            res["fit"].setdefault(sname, {})[d] = fr
    return res


def fix_fit_radius_3d(fr):
    """v5 C6: v4lib.core.fit_one writes the 2D Lagrangian radius R50 = M50^(1/2); in 3D it is
    M50^(1/3). Overwrite it (and add the 20/80 per cent radii)."""
    if fr.get("status") == "ok" and fr.get("M50"):
        fr["R50"] = fr["M50"] ** (1.0 / 3.0)
        for q in ("M20", "M80"):
            if fr.get(q):
                fr["R" + q[1:]] = fr[q] ** (1.0 / 3.0)
        fr["R_definition"] = "R_q/R_hm = (M_q/M_hm)^(1/3)"
    return fr

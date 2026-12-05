"""Per-model-pair analysis: samples, mass definitions, suppression curves, quantiles, fits,
per-object shifts, excess window, fragmentation upturn.

Samples
  field      every friends-of-friends group of the box; resampling unit = one of npatch^2 square
             patches of the box (the CDM and WDM runs share phases, so a patch is a matched pair
             of sub-volumes: a "patch-pair" bootstrap);
  sub_all    surviving subhaloes inside R_host of every ID-paired group with CDM n_fof >= host_min;
  sub_gt30   the same for paired groups with CDM M_host > host_cut_mhm * M_hm;
  sub_top30  the same for the n_top most massive CDM groups ("the 30 most massive groups").
             Resampling unit of the three subhalo samples = a (CDM group, WDM group) pair.

Mass definitions (all in particle masses of the run, divided by M_hm)
  field: fof   = FoF particle number;
         excl  = SUBFIND exclusive bound mass of the central at a = 1;
         incl  = inclusive bound mass at a = 1 (central + all satellites of the group);
         *_partner = WDM groups counted at the mass of their object-matched CDM partner group
                     (central <-> central tracer match; unmatched groups keep their own mass).
  sub:   excl  = SUBFIND exclusive M_peak;  incl = inclusive M_peak (see inclusive.py);
         *_partner = WDM subhaloes counted at the M_peak of their tracer-matched CDM partner
                     branch (any branch; unmatched keep their own mass);
         *_hostnorm = own-mass counts with the ratio divided by sum(M_host,WDM)/sum(M_host,CDM).
"""
import math
import numpy as np
from . import stats as st
from . import matching as mt

KAPPA_WW = 4.0 * 10.1 / math.pi ** 3  # Wang & White (2007) constant as transcribed in wdm.rs


class Config:
    dex = 0.15              # bin width in log10(M/M_hm); edges at integer multiples -> shared by all models
    m_complete = 160.0      # completeness limit in particles of the run (subhaloes and field groups)
    host_min = 1000.0       # minimum CDM n_fof of a paired group
    n_top = 30
    host_cut_mhm = 30.0
    npatch = 10
    n_boot = 1000
    n_boot_fit = 60
    do_fit = True
    seed = 20261129
    window = (316.9786 / 300.0, 2000.0 / 300.0)   # the v3 "excess window", 1.06-6.67 M_hm
    min_ncdm_univ = 20      # minimum CDM count per bin for the universality test
    x_fit_max = 100.0
    up_dex = 0.1            # bin width of dn/dlnM for the upturn search
    up_mmin = 20.0          # finder minimum (particles)

    def __init__(self, **kw):
        for k, v in kw.items():
            if not hasattr(Config, k):
                raise KeyError(k)
            setattr(self, k, v)

    def as_dict(self):
        return {k: getattr(self, k) for k in dir(Config) if not k.startswith("_") and not callable(getattr(self, k))}


def xgrid(cfg):
    k = np.arange(int(round(-4 / cfg.dex)), int(round(5 / cfg.dex)) + 1)
    return 10.0 ** (cfg.dex * k)


def unit_hist(x, unit, n_units, edges):
    """Counts per (unit, bin) of values x."""
    out = np.zeros((n_units, len(edges) - 1))
    if len(x) == 0:
        return out
    b = np.searchsorted(edges, x, "right") - 1
    ok = (b >= 0) & (b < len(edges) - 1) & (unit >= 0)
    np.add.at(out, (unit[ok], b[ok]), 1.0)
    return out


def lookup(sorted_keys_order, keys, query):
    """Row index of each query id in keys (or -1)."""
    o = sorted_keys_order
    p = np.searchsorted(keys[o], query)
    p[p >= len(keys)] = 0
    hit = keys[o][p] == query if len(keys) else np.zeros(len(query), bool)
    return np.where(hit, o[p], -1)


# ----------------------------------------------------------------------------- selections
def counted_sats(M):
    """Boolean mask over branches: surviving, has been a satellite (a_infall not < 0), not the
    central branch of its group, inside R_host (minimum image).  The cosmo-analysis definition."""
    o = np.argsort(M.h_id)
    hrow = lookup(o, M.h_id, M.b_host)
    ok = (hrow >= 0) & M.b_surv & ~(np.isfinite(M.b_ainf) & (M.b_ainf < 0))
    h = np.where(hrow >= 0, hrow, 0)
    ok &= M.b_id != M.h_central[h]
    dx = (M.b_x - M.h_x[h] + M.box / 2) % M.box - M.box / 2
    dy = (M.b_y - M.h_y[h] + M.box / 2) % M.box - M.box / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        ok &= np.hypot(dx, dy) <= M.h_R[h]
    return ok, hrow


def central_branch_rows(M):
    """Branch row of the central of every group (-1 if the group has no bound central)."""
    o = np.argsort(M.b_id)
    r = lookup(o, M.b_id, M.h_central)
    r[M.h_central < 0] = -1
    return r


def pair_hosts(C, W, cfg):
    """Pair CDM groups (n_fof >= host_min) with WDM groups.

    Step 1 (mass-weighted tracer vote): every surviving CDM subhalo of the group that is the
    central or has M_peak >= m_complete is matched to a WDM branch (matching.py: shared most-bound
    IDs, else Lagrangian centroid; surviving branches first, then disrupted ones).  Each match
    votes for the WDM group of that branch (host_id_at_a1; for a disrupted branch the group its
    remnant ended in) with the a = 1 bound mass of the CDM subhalo; the WDM group with the
    largest vote is the partner.  This approximates the shared-particle pairing of cosmo-analysis
    (analysis/pairing.csv) without the particle membership lists.
    Step 2 (position): groups left unpaired take the nearest WDM group whose centre lies inside
    R_host of the CDM group (the runs share phases, so massive groups sit at the same place).
    In both steps the FoF masses must agree within a factor 3; if several CDM groups claim one
    WDM group the most massive CDM group keeps it.
    Returns (rows into C hosts, rows into W hosts), sorted by decreasing CDM n_fof, and a summary.
    """
    sel = np.where(C.h_nfof >= cfg.host_min)[0]
    sel = sel[np.argsort(-C.h_nfof[sel], kind="stable")]
    wrow = np.full(len(sel), -1, np.int64)
    how = np.zeros(len(sel), np.int8)   # 1 tracer vote, 3 position
    unit = np.full(len(C.h_id), -1, np.int64); unit[sel] = np.arange(len(sel))
    oc = np.argsort(C.h_id)
    hrow = lookup(oc, C.h_id, C.b_host)
    u = np.where(hrow >= 0, unit[np.where(hrow >= 0, hrow, 0)], -1)
    is_cen = C.b_id == C.h_central[np.where(hrow >= 0, hrow, 0)]
    rows = np.where(C.b_surv & (u >= 0) & (is_cen | (C.b_mpeak >= cfg.m_complete)))[0]
    if len(rows):
        p, method, _ = mt.match(C.b_tr[rows], C.b_mpeak[rows], W.b_tr, W.b_mpeak, W.b_surv, C.lattice, C.box)
        ow = np.argsort(W.h_id)
        wr = np.where(p >= 0, lookup(ow, W.h_id, W.b_host[np.where(p >= 0, p, 0)]), -1)
        ok = wr >= 0
        nw = len(W.h_id)
        key = u[rows][ok] * nw + wr[ok]
        uk, inv = np.unique(key, return_inverse=True)
        vote = np.bincount(inv, weights=np.maximum(C.b_ma1[rows][ok], 1.0), minlength=len(uk))
        ku, kw = uk // nw, uk % nw
        with np.errstate(divide="ignore", invalid="ignore"):
            r = W.h_nfof[kw] / C.h_nfof[sel[ku]]
        good = (r > 1 / 3) & (r < 3)
        ku, kw, vote = ku[good], kw[good], vote[good]
        o = np.lexsort((vote, ku))
        ku, kw = ku[o], kw[o]
        last = np.r_[ku[1:] != ku[:-1], True] if len(ku) else np.zeros(0, bool)
        wrow[ku[last]] = kw[last]
        how[ku[last]] = 1
    for i in np.where(wrow < 0)[0]:
        h = sel[i]
        dx = (W.h_x - C.h_x[h] + C.box / 2) % C.box - C.box / 2
        dy = (W.h_y - C.h_y[h] + C.box / 2) % C.box - C.box / 2
        d = np.hypot(dx, dy)
        near = np.where((d < C.h_R[h]) & (W.h_nfof > C.h_nfof[h] / 3) & (W.h_nfof < C.h_nfof[h] * 3))[0]
        if len(near):
            wrow[i] = near[np.argmin(d[near])]
            how[i] = 3
    seen, keep = set(), np.zeros(len(sel), bool)
    for i in np.where(wrow >= 0)[0]:      # already in decreasing CDM mass
        if int(wrow[i]) not in seen:
            seen.add(int(wrow[i])); keep[i] = True
    info = dict(n_cdm_hosts=int(len(sel)), n_paired=int(keep.sum()), frac_paired=float(keep.sum() / max(len(sel), 1)),
                n_by_tracer_vote=int((how[keep] == 1).sum()), n_by_position=int((how[keep] == 3).sum()),
                host_mass_ratio_sum=float(W.h_nfof[wrow[keep]].sum() / max(C.h_nfof[sel[keep]].sum(), 1)))
    return sel[keep], wrow[keep], info


def match_field(C, W):
    """Central <-> central pairs of FoF groups: for every WDM group with a bound central, the CDM
    branch matched to that central must itself be the central of its CDM group.
    Returns CDM host row per WDM host (-1 if unmatched)."""
    wb = central_branch_rows(W)
    have = np.where(wb >= 0)[0]
    out = np.full(len(W.h_id), -1, np.int64)
    if len(have) == 0:
        return out
    p, method, _ = mt.match(W.b_tr[wb[have]], W.b_mpeak[wb[have]], C.b_tr, C.b_mpeak, C.b_surv, C.lattice, C.box)
    ok = p >= 0
    pp = np.where(ok, p, 0)
    oc = np.argsort(C.h_id)
    crow = lookup(oc, C.h_id, C.b_host[pp])
    ok &= (crow >= 0) & C.b_surv[pp]
    ok &= C.h_central[np.where(crow >= 0, crow, 0)] == C.b_id[pp]
    out[have[ok]] = crow[ok]
    return out


# ----------------------------------------------------------------------------- fragmentation
def k_peak_2d(M, n=4000):
    """Wavenumber at which the 2D dimensionless linear power k^2 P(k) of the model peaks
    (P = k^n exp(-(k R_c)^2) T(k)^2, searched from the fundamental to the particle Nyquist)."""
    kf, kny = 2 * math.pi / M.box, math.pi * M.lattice / M.box
    k = np.exp(np.linspace(math.log(kf), math.log(kny), n + 1))
    p = k ** M.spec_n * np.exp(-(k * M.spec_rc) ** 2)
    if M.mhm is not None:
        p = p * (1 + (M.t_alpha * k) ** (2 * M.t_nu)) ** (-10.0 / M.t_nu)
    return float(k[np.argmax(k * k * p)])


def m_lim_particles(M):
    """Wang & White limit transcribed to 2D, in particles: kappa * pi / (d * k_peak)."""
    return KAPPA_WW * math.pi / (M.spacing * k_peak_2d(M))


def find_upturn(lm, y, rise=1.15):
    """Locate the low-mass upturn minimum of a curve y(ln M) sampled on a uniform grid.

    The curve is smoothed in log y with a (1,2,1)/4 kernel; the minimum is the first interior
    local minimum (scanning upward in mass) that is followed, at higher mass, by a rise of at
    least the factor `rise`; it is refined by a parabola through the three bins around it.
    Returns (ln M_min, status): 'ok'; 'below_range' if the curve rises from its first bin (the
    minimum is below the sampled range); 'none' if there is no minimum followed by a rise.
    """
    y = np.asarray(y, float)
    ok = y > 0
    if ok.sum() < 5:
        return float("nan"), "none"
    lm, ly = np.asarray(lm, float)[ok], np.log(y[ok])
    s = ly.copy()
    s[1:-1] = 0.25 * ly[:-2] + 0.5 * ly[1:-1] + 0.25 * ly[2:]
    lr = math.log(rise)
    imax = int(np.argmax(s))
    if imax > 0 and int(np.argmin(s[: imax + 1])) == 0 and s[imax] - s[0] >= lr:
        return float("nan"), "below_range"
    for i in range(1, len(s) - 1):
        if s[i] <= s[i - 1] and s[i] < s[i + 1] and s[i + 1:].max() - s[i] >= lr:
            a, b, c = s[i - 1], s[i], s[i + 1]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if den > 0 else 0.0
            return float(lm[i] + off * (lm[i + 1] - lm[i])), "ok"
    return float("nan"), "none"


def upturn(C, W, cfg, wts, patch_c, patch_w):
    """Field-group mass functions down to the finder minimum and the low-mass upturn.

    Tabulated per 0.1-dex bin from 20 particles: WDM and CDM dn/dlnM in FoF mass and in the
    exclusive bound mass of the central, and the fraction of groups with no bound central.
    The upturn minimum is located (find_upturn) in four curves, each with a patch bootstrap:
      ratio_fof  WDM/CDM count ratio in FoF mass          dn_fof   WDM dn/dlnM in FoF mass
      ratio_excl WDM/CDM count ratio in central bound mass dn_excl  WDM dn/dlnM in central bound mass
    The search is restricted to M <= M_hm (the upturn is a sub-cutoff feature).
    m_half_bound_{wdm,cdm}: the FoF mass above which more than half of the groups have a bound
    central subhalo.
    """
    nb = int(math.ceil(math.log10(C.h_nfof.max() * 1.01 / cfg.up_mmin) / cfg.up_dex))
    edges = cfg.up_mmin * 10 ** (cfg.up_dex * np.arange(nb + 1))
    lm = 0.5 * (np.log(edges[:-1]) + np.log(edges[1:]))
    n_units = cfg.npatch ** 2
    dlnm = cfg.up_dex * math.log(10)
    area = C.box ** 2
    mhm = W.mhm
    rng_ = (edges[1:] <= max(mhm, 4 * cfg.up_mmin) * 1.0001)
    out = dict(m_centre=np.exp(lm).tolist(), k_peak=k_peak_2d(W), m_lim_particles=m_lim_particles(W), spacing=W.spacing, k_hm=W.k_hm,
               m_search_max=float(edges[1:][rng_].max()))
    with np.errstate(divide="ignore", invalid="ignore"):
        nc_all = np.histogram(C.h_nfof, edges)[0]; nw_all = np.histogram(W.h_nfof, edges)[0]
        out["frac_no_bound_central_cdm"] = _nan(np.histogram(C.h_nfof[C.h_central < 0], edges)[0] / nc_all)
        out["frac_no_bound_central_wdm"] = _nan(np.histogram(W.h_nfof[W.h_central < 0], edges)[0] / nw_all)
    # FoF mass at which half of the groups have a bound central (isotonic crossing of the bound
    # fraction): the unbound groups are the population of the upturn
    for tag, M, pt in (("wdm", W, patch_w), ("cdm", C, patch_c)):
        ha = unit_hist(M.h_nfof, pt, n_units, edges)
        hb = unit_hist(M.h_nfof[M.h_central >= 0], pt[M.h_central >= 0], n_units, edges)
        q, _ = st.boot_quantiles(np.exp(lm), ha, hb, wts, levels=(0.5,))
        dd = dict(q[0.5])
        dd["over_m_lim"] = (dd["best"] / m_lim_particles(M)) if dd["best"] else None
        dd["over_mhm"] = (dd["best"] / mhm) if dd["best"] else None
        out["m_half_bound_" + tag] = dd
    for d, mc, mw in (("fof", C.h_nfof, W.h_nfof), ("excl", C.h_mcen, W.h_mcen)):
        hc, hw = unit_hist(mc, patch_c, n_units, edges), unit_hist(mw, patch_w, n_units, edges)
        c0, w0 = hc.sum(0), hw.sum(0)
        cb, wb = wts @ hc, wts @ hw
        out["n_wdm_" + d], out["n_cdm_" + d] = w0.tolist(), c0.tolist()
        out["dn_dlnm_wdm_" + d], out["dn_dlnm_cdm_" + d] = (w0 / area / dlnm).tolist(), (c0 / area / dlnm).tolist()
        out["dn_dlnm_wdm_%s_err" % d] = (np.std(wb, axis=0, ddof=1) / area / dlnm).tolist()
        for name, f0, fb in (("dn", w0, wb), ("ratio", np.where(c0 > 0, w0 / np.maximum(c0, 1), 0.0), np.where(cb > 0, wb / np.maximum(cb, 1), 0.0))):
            v, status = find_upturn(lm[rng_], f0[rng_])
            bs = []
            for i in range(len(wts)):
                vb, sb = find_upturn(lm[rng_], fb[i][rng_])
                bs.append(math.exp(vb) if sb == "ok" else float("nan"))
            dd = st.summarize(math.exp(v) if status == "ok" else float("nan"), bs, status)
            dd["over_m_lim"] = (dd["best"] / out["m_lim_particles"]) if dd["best"] else None
            dd["over_mhm"] = (dd["best"] / mhm) if dd["best"] else None
            out[f"min_{name}_{d}"] = dd
    return out


# ----------------------------------------------------------------------------- the pair analysis
FIT_DEFS = {"field": ("fof", "excl", "incl", "excl_partner"),
            "sub_all": ("excl", "incl", "excl_partner", "incl_partner"),
            "sub_gt30": ("excl", "incl", "excl_partner", "incl_partner")}
OBJ_BINS = tuple((10 ** (0.5 * i), 10 ** (0.5 * (i + 1))) for i in range(-3, 4))   # half-dex bins, 0.03 .. 100 M_hm


def _median_ratio(lr, rng, nb=500):
    """Median of W/C from log ratios with a bootstrap error over objects."""
    lr = np.asarray(lr, float)
    lr = lr[np.isfinite(lr)]
    if len(lr) < 5:
        return dict(n=int(len(lr)), median=None)
    idx = rng.integers(0, len(lr), size=(nb, len(lr)))
    bm = np.median(lr[idx], axis=1)
    return dict(n=int(len(lr)), median=float(np.exp(np.median(lr))), err=float(np.std(bm, ddof=1) * np.exp(np.median(lr))),
                lo=float(np.exp(np.percentile(bm, 16))), hi=float(np.exp(np.percentile(bm, 84))),
                log10_p16=float(np.percentile(lr, 16) / math.log(10)), log10_p84=float(np.percentile(lr, 84) / math.log(10)),
                frac_w_gt_c=float(np.mean(lr > 0)), mean_log=float(np.exp(lr.mean())))


def per_object(mw, mc, mhm, cfg, rng, m_complete):
    """Symmetric per-object ratios: pairs selected by their geometric-mean mass (in M_hm)."""
    mw, mc = np.asarray(mw, float), np.asarray(mc, float)
    ok = (mw > 0) & (mc > 0)
    mw, mc = mw[ok], mc[ok]
    g = np.sqrt(mw * mc)
    lr = np.log(mw / mc)
    w_lo = max(cfg.window[0] * mhm, m_complete)
    out = dict(window=_median_ratio(lr[(g >= w_lo) & (g < cfg.window[1] * mhm)], rng),
               above_complete=_median_ratio(lr[g >= m_complete], rng), bins=[])
    out["window"]["window_above_complete"] = bool(cfg.window[0] * mhm >= m_complete)
    out["window"]["x_lo"], out["window"]["x_hi"] = w_lo / mhm, cfg.window[1]
    for lo, hi in OBJ_BINS:
        k = (g >= lo * mhm) & (g < hi * mhm) & (g >= m_complete)
        d = _median_ratio(lr[k], rng)
        d.update(x_lo=lo, x_hi=hi, x_geomean=float(np.exp(np.mean(np.log(g[k] / mhm)))) if k.any() else None)
        out["bins"].append(d)
    return out


def analyse_pair(C, W, cfg, keep_boot=False):
    """Everything for one WDM model against its CDM partner run.  Returns a JSON-able dict
    (plus '_boot' arrays if keep_boot)."""
    mhm = W.mhm
    edges = xgrid(cfg)
    xc = np.sqrt(edges[:-1] * edges[1:])
    valid = edges[:-1] * mhm >= cfg.m_complete * (1 - 1e-9)
    res = dict(M_hm=mhm, M_hm_mass=mhm * W.mp, particle_mass=W.mp, k_hm=W.k_hm, lattice=W.lattice, seed=W.seed, dir_cdm=C.dir, dir_wdm=W.dir,
               m_complete=cfg.m_complete, x_complete=cfg.m_complete / mhm,
               n_groups=dict(cdm=int(len(C.h_id)), wdm=int(len(W.h_id))),
               frac_groups_without_bound_central=dict(cdm=float((C.h_central < 0).mean()), wdm=float((W.h_central < 0).mean())))
    boot = {}
    counts = {}   # (sample, def) -> (Cu, Wu, wts, norm_c, norm_w)

    # ---------------- field
    P = cfg.npatch
    patch = lambda M: (np.floor(M.h_x / M.box * P).astype(np.int64) % P) * P + (np.floor(M.h_y / M.box * P).astype(np.int64) % P)
    pc, pw = patch(C), patch(W)
    wts_f = st.boot_weights(st.rng_for(cfg.seed, f"patch|{P}"), P * P, cfg.n_boot)
    fpart = match_field(C, W)
    has = fpart >= 0
    fc = np.where(has, fpart, 0)
    fdef = {"fof": (C.h_nfof, W.h_nfof), "excl": (C.h_mcen, W.h_mcen), "incl": (C.h_incl, W.h_incl)}
    for d, (mc, mw) in fdef.items():
        counts[("field", d)] = (mc / mhm, pc, mw / mhm, pw, P * P, wts_f, None, None)
        counts[("field", d + "_partner")] = (mc / mhm, pc, np.where(has, mc[fc], mw) / mhm, pw, P * P, wts_f, None, None)
    big = W.h_nfof >= cfg.m_complete
    res["field_matching"] = dict(n_wdm_groups_ge_complete=int(big.sum()), frac_with_bound_central=float((W.h_central[big] >= 0).mean()) if big.any() else None,
                                 frac_matched_central_to_central=float(has[big].mean()) if big.any() else None)
    rng_o = st.rng_for(cfg.seed, "objects")
    res["per_object"] = {"field": {d: per_object(mw[has], mc[fc[has]], mhm, cfg, rng_o, cfg.m_complete) for d, (mc, mw) in fdef.items()}}
    # matched-central mass budget (panel J2): bound fractions of the same objects
    budget = []
    for lo, hi in OBJ_BINS:
        g = np.sqrt(W.h_nfof[has] * C.h_nfof[fc[has]])
        k = (g >= lo * mhm) & (g < hi * mhm) & (g >= cfg.m_complete)
        if k.sum() >= 5:
            iw, ic = np.where(has)[0][k], fc[has][k]
            budget.append(dict(x_lo=lo, x_hi=hi, n=int(k.sum()),
                               excl_over_fof_cdm=float(np.median(C.h_mcen[ic] / C.h_nfof[ic])), excl_over_fof_wdm=float(np.median(W.h_mcen[iw] / W.h_nfof[iw])),
                               incl_over_fof_cdm=float(np.median(C.h_incl[ic] / C.h_nfof[ic])), incl_over_fof_wdm=float(np.median(W.h_incl[iw] / W.h_nfof[iw])),
                               nsat_cdm=float(np.mean(C.h_nsub[ic] - 1)), nsat_wdm=float(np.mean(W.h_nsub[iw] - 1))))
    res["matched_central_budget"] = budget

    # ---------------- subhaloes
    hc, hw, pinfo = pair_hosts(C, W, cfg)
    res["pairing"] = pinfo
    sat_c, hrow_c = counted_sats(C)
    sat_w, hrow_w = counted_sats(W)
    n_pairs = len(hc)
    unit_of_c = np.full(len(C.h_id), -1, np.int64); unit_of_c[hc] = np.arange(n_pairs)
    unit_of_w = np.full(len(W.h_id), -1, np.int64); unit_of_w[hw] = np.arange(n_pairs)
    ic = np.where(sat_c & (unit_of_c[np.where(hrow_c >= 0, hrow_c, 0)] >= 0))[0]
    iw = np.where(sat_w & (unit_of_w[np.where(hrow_w >= 0, hrow_w, 0)] >= 0))[0]
    uc, uw = unit_of_c[hrow_c[ic]], unit_of_w[hrow_w[iw]]
    # object matching WDM sat -> CDM branch
    p, method, _ = mt.match(W.b_tr[iw], W.b_mpeak[iw], C.b_tr, C.b_mpeak, C.b_surv, C.lattice, C.box)
    hp = p >= 0
    pp = np.where(hp, p, 0)
    part_counted = hp & sat_c[pp] & (unit_of_c[np.where(hrow_c[pp] >= 0, hrow_c[pp], 0)] == uw)
    kbig = W.b_mpeak[iw] >= cfg.m_complete
    res["sub_matching"] = dict(n_wdm_sats=int(len(iw)), n_cdm_sats=int(len(ic)), n_wdm_ge_complete=int(kbig.sum()),
                               frac_matched=float(hp[kbig].mean()) if kbig.any() else None,
                               frac_by_ids=float((method[kbig] == mt.METHOD_IDS).mean()) if kbig.any() else None,
                               frac_partner_counted_sat=float(part_counted[kbig].mean()) if kbig.any() else None,
                               frac_partner_disrupted=float((hp & ~C.b_surv[pp])[kbig].mean()) if kbig.any() else None)
    sdef = {"excl": (C.b_mpeak, W.b_mpeak), "incl": (C.b_mpeak_incl, W.b_mpeak_incl)}
    sel_units = {"sub_all": np.ones(n_pairs, bool), "sub_gt30": C.h_nfof[hc] > cfg.host_cut_mhm * mhm,
                 "sub_top30": np.isin(hc, np.argsort(-C.h_nfof, kind="stable")[: cfg.n_top])}
    res["samples"] = {}
    patch_of_unit = {}
    for sname, um in sel_units.items():
        ids = np.where(um)[0]
        remap = np.full(n_pairs, -1, np.int64); remap[ids] = np.arange(len(ids))
        nu = len(ids)
        wts = st.boot_weights(st.rng_for(cfg.seed, f"hosts|{sname}|{nu}"), nu, cfg.n_boot)
        mhc, mhw = C.h_nfof[hc[ids]], W.h_nfof[hw[ids]]
        res["samples"][sname] = dict(n_pairs=int(nu), host_mass_ratio_sum=float(mhw.sum() / mhc.sum()) if nu else None,
                                     median_host_over_mhm=float(np.median(mhc) / mhm) if nu else None)
        for d, (mc, mw) in sdef.items():
            patch_of_unit[sname] = pc[hc[ids]]
            counts[(sname, d)] = (mc[ic] / mhm, remap[uc], mw[iw] / mhm, remap[uw], nu, wts, None, None)
            counts[(sname, d + "_hostnorm")] = (mc[ic] / mhm, remap[uc], mw[iw] / mhm, remap[uw], nu, wts, mhc, mhw)
            counts[(sname, d + "_partner")] = (mc[ic] / mhm, remap[uc], np.where(hp, mc[pp], mw[iw]) / mhm, remap[uw], nu, wts, None, None)
        # mu = m / M_host bins
        if nu:
            mu_edges = 10.0 ** np.arange(-4.5, 0.01, 0.25)
            mu = {}
            for d, (mc, mw) in sdef.items():
                kc, kw = mc[ic] >= cfg.m_complete, mw[iw] >= cfg.m_complete
                cu = unit_hist((mc[ic] / C.h_nfof[hrow_c[ic]])[kc], remap[uc][kc], nu, mu_edges)
                wu = unit_hist((mw[iw] / W.h_nfof[hrow_w[iw]])[kw], remap[uw][kw], nu, mu_edges)
                r, e, _ = st.boot_ratio(cu, wu, wts)
                mu[d] = dict(mu=np.sqrt(mu_edges[:-1] * mu_edges[1:]).tolist(), n_cdm=cu.sum(0).tolist(), n_wdm=wu.sum(0).tolist(),
                             ratio=_nan(r), err=_nan(e))
            res["samples"][sname]["mu_binned"] = mu
    # per-object shifts of matched counted-satellite pairs (all paired groups)
    k = part_counted
    res["per_object"]["sub"] = {"excl": per_object(W.b_mpeak[iw][k], C.b_mpeak[pp][k], mhm, cfg, rng_o, cfg.m_complete),
                                "incl": per_object(W.b_mpeak_incl[iw][k], C.b_mpeak_incl[pp][k], mhm, cfg, rng_o, cfg.m_complete),
                                "n_pairs": int(k.sum())}
    g = np.sqrt(W.b_mpeak[iw][k] * C.b_mpeak[pp][k])
    kw_ = (g >= max(cfg.window[0] * mhm, cfg.m_complete)) & (g < cfg.window[1] * mhm)
    res["per_object"]["sub"]["vpeak_window"] = _median_ratio(np.log(W.b_vpeak[iw][k][kw_] / C.b_vpeak[pp][k][kw_]), rng_o)
    lr = np.log10(W.b_mpeak[iw][k][kw_] / C.b_mpeak[pp][k][kw_])
    hb = np.linspace(-1, 1, 41)
    res["per_object"]["sub"]["hist_window_excl"] = dict(centres=(0.5 * (hb[:-1] + hb[1:])).tolist(),
                                                        frac=(np.histogram(np.clip(lr, -0.999, 0.999), hb)[0] / max(len(lr), 1)).tolist())
    top = sel_units["sub_top30"][uw]
    res["per_object"]["sub_top30"] = {"excl": per_object(W.b_mpeak[iw][k & top], C.b_mpeak[pp][k & top], mhm, cfg, rng_o, cfg.m_complete),
                                      "incl": per_object(W.b_mpeak_incl[iw][k & top], C.b_mpeak_incl[pp][k & top], mhm, cfg, rng_o, cfg.m_complete)}

    # ---------------- curves, quantiles, window, fits
    res["curves"], res["quantiles"], res["window"], res["fit"] = {}, {}, {}, {}
    for (sname, d), (xv_c, un_c, xv_w, un_w, nu, wts, nc_, nw_) in counts.items():
        cu, wu = unit_hist(xv_c, un_c, nu, edges), unit_hist(xv_w, un_w, nu, edges)
        cu_v, wu_v = cu[:, valid], wu[:, valid]
        r, e, rb = st.boot_ratio(cu_v, wu_v, wts, nc_, nw_)
        n_c, n_w = cu_v.sum(0), wu_v.sum(0)
        res["curves"].setdefault(sname, {})[d] = dict(x=xc[valid].tolist(), x_lo=edges[:-1][valid].tolist(), x_hi=edges[1:][valid].tolist(),
                                                     n_cdm=n_c.tolist(), n_wdm=n_w.tolist(), ratio=_nan(r), err=_nan(e))
        q, qb = st.boot_quantiles(xc[valid], cu_v, wu_v, wts, norm_c=nc_, norm_w=nw_)
        qd = {}
        for lev, s in q.items():
            s = dict(s)
            for key in ("best", "lo", "hi", "lo95", "hi95"):
                s["R_" + key] = math.sqrt(s[key]) if s.get(key) else None
            qd[f"M{int(round(lev * 100))}"] = s
        res["quantiles"].setdefault(sname, {})[d] = qd
        if keep_boot:
            boot[(sname, d)] = dict(qb=qb, cb=(wts @ cu_v)[: cfg.n_boot_fit], wb=(wts @ wu_v)[: cfg.n_boot_fit], c0=n_c, w0=n_w)
            if sname != "field" and nu and nc_ is None:
                # the same counts aggregated to box patches (patch of the CDM group) and resampled with
                # the shared patch multiplicities: comparable replicate by replicate between runs of one seed
                agg = np.zeros((P * P, nu)); agg[patch_of_unit[sname], np.arange(nu)] = 1.0
                boot[(sname, d)]["qb_patch"] = st.boot_quantiles(xc[valid], agg @ cu_v, agg @ wu_v, wts_f)[1]
        # the excess window: objects with M/M_hm in [1.06, 6.67); the lower edge is raised to the
        # completeness limit when that is higher (flagged)
        w_lo = max(cfg.window[0], cfg.m_complete / mhm)
        if w_lo < cfg.window[1] and nu:
            we = np.array([w_lo, cfg.window[1]])
            cw_, ww_ = unit_hist(xv_c, un_c, nu, we), unit_hist(xv_w, un_w, nu, we)
            if cw_.sum() > 0:
                rw, ew, _ = st.boot_ratio(cw_, ww_, wts, nc_, nw_)
                res["window"].setdefault(sname, {})[d] = dict(ratio=_f(rw[0]), err=_f(ew[0]), n_cdm=float(cw_.sum()), n_wdm=float(ww_.sum()),
                                                             x_lo=float(w_lo), x_hi=float(cfg.window[1]), truncated_at_completeness=bool(w_lo > cfg.window[0]))
        if cfg.do_fit and sname in FIT_DEFS and d in FIT_DEFS[sname]:
            res["fit"].setdefault(sname, {})[d] = fit_one(edges[:-1][valid], edges[1:][valid], n_c, n_w,
                                                           (wts @ cu_v)[: cfg.n_boot_fit], (wts @ wu_v)[: cfg.n_boot_fit], cfg)
    # ---------------- upturn
    res["upturn"] = upturn(C, W, cfg, wts_f, pc, pw)
    if keep_boot:
        res["_boot"] = boot
        res["_pairs"] = (C.h_id[hc], W.h_id[hw])
    return res


def fit_one(x_lo, x_hi, n_c, n_w, cb, wb, cfg):
    """Parametric fit in (M50, s, beta) with bootstrap intervals; beta gets a one-sided lower bound."""
    k = (x_hi <= cfg.x_fit_max) & ((n_c + n_w) > 0)
    if k.sum() < 4 or n_w[k].sum() < 20:
        return dict(status="too_few_bins")
    D = st.FitData(x_lo[k], x_hi[k], n_c[k], n_w[k])
    m50, s, beta, nll = st.fit_supp(D)
    out = dict(status="ok", M50=m50, s=s, beta=beta, nll=nll, n_bins=int(k.sum()),
               M20=st.supp_quantile(m50, s, beta, 0.2), M80=st.supp_quantile(m50, s, beta, 0.8),
               x_min_fit=float(x_lo[k].min()), M50_below_range=bool(m50 < x_lo[k].min()),
               beta_at_bound=bool(beta > 0.98 * st.BETA_MAX or beta < 1.02 * st.BETA_MIN))
    fb = np.clip(D.fbin(m50, s, beta), 1e-12, 1e6)
    pb, nt = fb / (1 + fb), n_c[k] + n_w[k]
    out["chi2"] = float((((n_w[k] - nt * pb) ** 2) / np.maximum(nt * pb * (1 - pb), 1e-12)).sum())
    out["dof"] = int(k.sum()) - 3
    out["chi2_p"] = st.chi2_sf(out["chi2"], out["dof"]) if out["dof"] > 0 else None
    bs = []
    for i in range(len(cb)):
        D.set_counts(cb[i][k], wb[i][k])
        bs.append(st.fit_supp(D, start=(m50, s, beta))[:3])
    if bs:
        bs = np.array(bs)
        for j, name in enumerate(("M50", "s", "beta")):
            p = np.percentile(bs[:, j], [16, 84, 2.5, 97.5, 5])
            out[name + "_lo"], out[name + "_hi"], out[name + "_lo95"], out[name + "_hi95"] = map(float, p[:4])
            if name == "beta":
                out["beta_lower_bound_95_one_sided"] = float(p[4])
        out["corr_ln_beta_ln_s"] = float(np.corrcoef(np.log(bs[:, 2]), np.log(bs[:, 1]))[0, 1]) if np.ptp(bs[:, 2]) > 0 and np.ptp(bs[:, 1]) > 0 else None
    out["R50"] = math.sqrt(m50)
    return out


def _f(x):
    x = float(x)
    return x if math.isfinite(x) else None


def _nan(a):
    return [_f(v) for v in np.asarray(a, float)]

"""3D (subfind3d catalogues) analysis for v5: the same FoF-window central-pair rule and estimators
as d2.py, depth tests, and the M200c counter-shift diagnostics (C4) from the a = 1 particles.
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "v3d"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "v4"))
from v3dlib import io as io3, core as c3, match as mt3  # noqa: E402
from v4lib import stats as st4  # noqa: E402
from . import estimators as es  # noqa: E402
from .d2 import threshold_specs, WINDOW  # noqa: E402


class Cfg:
    m_complete = 160.0
    npatch = 4
    n_boot = 2000
    seed = 20261129
    window = WINDOW
    host_min = 1000.0

    def __init__(self, **kw):
        for k, v in kw.items():
            if not hasattr(Cfg, k):
                raise KeyError(k)
            setattr(self, k, v)


def patch_of(M, P):
    return (np.floor(M.h_pos / M.box * P).astype(np.int64) % P) @ np.array([1, P, P * P])


def satellites_a1(M):
    k = ~M.s_cen & (M.s_gid >= 0)
    return M.s_gid[k].astype(np.int64), M.s_n[k].astype(float)


def prepare(C, W, cfg):
    fpart, info = c3.field_match(C, W)
    iw = np.where(fpart >= 0)[0]
    ic = fpart[iw]
    ok = (W.h_excl[iw] > 0) & (C.h_excl[ic] > 0)
    return dict(C=C, W=W, mhm=W.mhm, iw=iw[ok], ic=ic[ok], fpart=fpart, match_info=info, patch_c=patch_of(C, cfg.npatch),
                sat_c=satellites_a1(C), sat_w=satellites_a1(W))


def window_mask(fw, fc, mhm, cfg, m_complete=None):
    mc = cfg.m_complete if m_complete is None else m_complete
    g = np.sqrt(fw * fc)
    return (g >= max(cfg.window[0] * mhm, mc)) & (g < cfg.window[1] * mhm)


FDEF = lambda M: dict(fof=M.h_nfof, excl=M.h_excl, incl=M.h_incl, m200c=M.h_m200c, m200m=M.h_m200m)


def field_double_ratios(P, cfg, label=""):
    C, W, iw, ic, mhm = P["C"], P["W"], P["iw"], P["ic"], P["mhm"]
    k = window_mask(W.h_nfof[iw], C.h_nfof[ic], mhm, cfg)
    a, b = iw[k], ic[k]
    u = P["patch_c"][b]
    rng = st4.rng_for(cfg.seed, f"dr3|{label}|{mhm:g}")
    fw, fc = FDEF(W), FDEF(C)
    out = dict(n_pairs=int(k.sum()), selection="FoF-window central pairs", x_lo=max(cfg.window[0], cfg.m_complete / mhm), x_hi=cfg.window[1])
    # v5.1 hurdle: pair has subtracted substructure (incl > excl) in either member
    sub = (fw["incl"][a] > fw["excl"][a] + 1e-6) | (fc["incl"][b] > fc["excl"][b] + 1e-6)
    for num, den in (("excl", "fof"), ("incl", "fof"), ("excl", "incl"), ("m200c", "fof"), ("m200m", "fof"), ("m200c", "m200m")):
        out[f"{num}_over_{den}"] = es.double_ratio(fw[num][a], fw[den][a], fc[num][b], fc[den][b], rng, cfg.n_boot, u,
                                                   sub=sub if num == "excl" else None)
    for d in fw:
        out["shift_" + d] = es.shift(fw[d][a], fc[d][b], rng, cfg.n_boot, u)
    # dropped by the requirement M_excl > 0 (fraction of tracer-matched window pairs)
    ia, ib = np.where(P["fpart"] >= 0)[0], P["fpart"][P["fpart"] >= 0]
    kall = window_mask(W.h_nfof[ia], C.h_nfof[ib], mhm, cfg)
    out["frac_window_pairs_dropped_excl_le_0"] = float(1 - k.sum() / max(kall.sum(), 1))
    # per-object ln double ratios and blocks, for the seed-combined estimator (pickle only)
    obj = dict(units=u, sub_excl=sub)
    with np.errstate(divide="ignore", invalid="ignore"):
        for num, den in (("excl", "fof"), ("incl", "fof"), ("m200c", "fof"), ("m200m", "fof"), ("m200c", "m200m")):
            obj[f"{num}_over_{den}"] = np.log(fw[num][a] / fc[num][b]) - np.log(fw[den][a] / fc[den][b])
        for d in fw:
            obj["shift_" + d] = np.log(fw[d][a] / fc[d][b])
    out["_obj"] = obj
    return out


def depth_tests(P, cfg, label=""):
    C, W, iw, ic, mhm = P["C"], P["W"], P["iw"], P["ic"], P["mhm"]
    k = window_mask(W.h_nfof[iw], C.h_nfof[ic], mhm, cfg)
    a, b = iw[k], ic[k]
    u = P["patch_c"][b]
    rng = st4.rng_for(cfg.seed, f"depth3|{label}|{mhm:g}")
    out = {}
    for name, sp in threshold_specs(mhm):
        if sp["kind"] == "particles":
            if sp["thr"] < 20.0 - 1e-9:
                out[name] = dict(status="threshold below the finder minimum (20 particles)", thr=sp["thr"])
                continue
            tc, tw = np.full(len(C.h_nfof), sp["thr"]), np.full(len(W.h_nfof), sp["thr"])
        else:
            tc, tw = np.maximum(sp["mu"] * C.h_nfof, 20.0), np.maximum(sp["mu"] * W.h_nfof, 20.0)
        sat_c, sat_w = P["sat_c"], P["sat_w"]
        ec = es.excl_with_threshold(C.h_excl, sat_c[0], sat_c[1], tc)
        ew = es.excl_with_threshold(W.h_excl, sat_w[0], sat_w[1], tw)
        sub = (C.h_incl[b] > ec[b] + 1e-6) | (W.h_incl[a] > ew[a] + 1e-6)
        d = es.double_ratio(ew[a], W.h_nfof[a], ec[b], C.h_nfof[b], rng, cfg.n_boot, u, sub=sub)
        d.update(spec=sp, depth_N_hm_over_thr=(mhm / sp["thr"]) if sp["kind"] == "particles" else None)
        with np.errstate(divide="ignore", invalid="ignore"):
            d["_lr"] = np.log(ew[a] / ec[b]) - np.log(W.h_nfof[a] / C.h_nfof[b])
        d["_units"] = u
        d["_sub"] = sub
        out[name] = d
    fs = {}
    for mu in (0.002, 0.005, 0.02, 0.05):
        fc_ = es.fsub_above(C.h_nfof, P["sat_c"][0], P["sat_c"][1], mu)[b]
        fw_ = es.fsub_above(W.h_nfof, P["sat_w"][0], P["sat_w"][1], mu)[a]
        fs[f"mu_{mu:g}"] = dict(fsub_cdm_median=float(np.median(fc_)) if len(b) else None, fsub_wdm_median=float(np.median(fw_)) if len(a) else None,
                                fsub_cdm_mean=float(np.mean(fc_)) if len(b) else None, fsub_wdm_mean=float(np.mean(fw_)) if len(a) else None,
                                fsub_cdm_frac_zero=float(np.mean(fc_ == 0)) if len(b) else None, fsub_wdm_frac_zero=float(np.mean(fw_ == 0)) if len(a) else None,
                                resolved=bool(mu * 2 * mhm >= 20))
    out["fsub_window"] = fs
    cc = {}
    for mcomp in (160.0, 320.0, 640.0):
        kk = window_mask(W.h_nfof[iw], C.h_nfof[ic], mhm, cfg, mcomp)
        cc[f"m_complete_{mcomp:g}"] = es.double_ratio(W.h_excl[iw[kk]], W.h_nfof[iw[kk]], C.h_excl[ic[kk]], C.h_nfof[ic[kk]], rng, cfg.n_boot, P["patch_c"][ic[kk]])
    out["completeness"] = cc
    return out


def sub_same_objects(C, W, cfg, label=""):
    """3D satellites: excl / FoF (pre-infall FoF M_peak) and excl / incl double ratios on counted
    satellite pairs (v3d rule), window on the whole-branch exclusive M_peak. Needs the ID maps
    for host pairing; returns a status if they are absent."""
    try:
        sc, gc_ = C.maps(); sw, gw_ = W.maps()
    except (FileNotFoundError, OSError, AssertionError) as e:
        return dict(status=f"no ID maps ({e.__class__.__name__}); satellites not analysed")
    host_min = cfg.host_min * (C.n_side / 128.0) ** 3 * (20.0 / C.box) ** 3   # 1000 particles of the 128^3 / L20 mass
    sel = np.where(C.h_nfof >= host_min)[0]
    hp, _ = mt3.pair_groups_by_particles(gc_, gw_, len(C.h_nfof), len(W.h_nfof))
    hc = sel[hp[sel] >= 0]; hw = hp[hc]
    unit_c = np.full(len(C.h_nfof), -1, np.int64); unit_c[hc] = np.arange(len(hc))
    unit_w = np.full(len(W.h_nfof), -1, np.int64); unit_w[hw] = np.arange(len(hc))
    ic, iw = c3.counted_sats(C, unit_c), c3.counted_sats(W, unit_w)
    uw = unit_w[W.b_host[iw]]
    p, method, _ = mt3.match(W.b_tr[iw], W.b_mpeak[iw], C.b_tr, C.b_mpeak, C.b_surv, C.n_side, C.box)
    hpm = p >= 0
    pp = np.maximum(p, 0)
    cu = np.full(len(C.b_id), -1, np.int64); cu[ic] = unit_c[C.b_host[ic]]
    part = hpm & (cu[pp] == uw)
    a0, b0, u0, m0 = iw[part], pp[part], uw[part], method[part]
    rng = st4.rng_for(cfg.seed, f"sub3|{label}|{W.mhm:g}")
    lo_edge, hi_edge = max(cfg.window[0] * W.mhm, cfg.m_complete), cfg.window[1] * W.mhm
    out = dict(n_matched_pairs=int(len(a0)), frac_by_ids_all=float((m0 == mt3.METHOD_IDS).mean()) if len(a0) else None,
               matching_rule="WDM satellite branch -> CDM branch by >= 2 shared most-bound tracer IDs (survivors first); "
                             "fallback: nearest branch whose tracer Lagrangian centroid lies within 0.5 R_L and within x3 in M_peak")
    # v5.1 primary window: pre-infall FoF peak mass (the satellite analogue of the central FoF window);
    # every pre-infall quantity must be defined (> 0) in both members.
    pre = (W.b_fof_pre[a0] > 0) & (C.b_fof_pre[b0] > 0) & (W.b_excl_pre[a0] > 0) & (C.b_excl_pre[b0] > 0) & \
          (W.b_incl_pre[a0] > 0) & (C.b_incl_pre[b0] > 0) & (W.b_nlast[a0] > 0) & (C.b_nlast[b0] > 0)
    gpre = np.sqrt(np.where(pre, W.b_fof_pre[a0] * C.b_fof_pre[b0], 0))
    kpre = pre & (gpre >= lo_edge) & (gpre < hi_edge)
    # v5 window (whole-branch exclusive M_peak), kept for comparison
    gwh = np.sqrt(W.b_mpeak[a0] * C.b_mpeak[b0])
    kwh = (gwh >= lo_edge) & (gwh < hi_edge)
    out["frac_wholewin_without_pre_infall"] = float(1 - (kwh & pre).sum() / max(kwh.sum(), 1))
    QTY = [("excl_over_fof_pre", "b_mpeak", "b_fof_pre"),             # whole-branch excl / pre-infall FoF (mixed epochs)
           ("excl_pre_over_fof_pre", "b_excl_pre", "b_fof_pre"),
           ("excl_pre_over_incl_pre", "b_excl_pre", "b_incl_pre"),
           ("incl_pre_over_fof_pre", "b_incl_pre", "b_fof_pre"),
           ("excl_a1_over_excl_pre", "b_nlast", "b_excl_pre")]         # retained fraction at a = 1 (tides / truncation)
    objs = {}
    for tag, kk in (("", kpre), ("wholewin:", kwh)):
        a, b, u, meth = a0[kk], b0[kk], u0[kk], m0[kk]
        ids = meth == mt3.METHOD_IDS
        out[tag + "n"] = int(kk.sum())
        out[tag + "n_hosts"] = int(len(np.unique(u)))
        out[tag + "frac_by_ids"] = float(ids.mean()) if len(a) else None
        out[tag + "n_fallback"] = int((~ids).sum())
        subp = (W.b_incl_pre[a] > W.b_excl_pre[a] + 1e-6) | (C.b_incl_pre[b] > C.b_excl_pre[b] + 1e-6)
        for q, num, den in QTY:
            sb = subp if q in ("excl_pre_over_incl_pre", "excl_pre_over_fof_pre") else None
            out[tag + q] = es.double_ratio(getattr(W, num)[a], getattr(W, den)[a], getattr(C, num)[b], getattr(C, den)[b], rng, cfg.n_boot, u, sub=sb)
            out[tag + q + "_ids_only"] = es.double_ratio(getattr(W, num)[a][ids], getattr(W, den)[a][ids], getattr(C, num)[b][ids], getattr(C, den)[b][ids],
                                                        rng, cfg.n_boot, u[ids], sub=sb[ids] if sb is not None else None)
            if tag == "":
                with np.errstate(divide="ignore", invalid="ignore"):
                    objs[q] = np.log(getattr(W, num)[a] / getattr(C, num)[b]) - np.log(getattr(W, den)[a] / getattr(C, den)[b])
        for d, at in (("excl", "b_mpeak"), ("excl_pre", "b_excl_pre"), ("incl_pre", "b_incl_pre"), ("fof_pre", "b_fof_pre"), ("excl_a1", "b_nlast")):
            out[tag + "shift_" + d] = es.shift(getattr(W, at)[a], getattr(C, at)[b], rng, cfg.n_boot, u)
            if tag == "":
                with np.errstate(divide="ignore", invalid="ignore"):
                    objs["shift_" + d] = np.log(getattr(W, at)[a] / getattr(C, at)[b])
        if tag == "":
            objs.update(units=u, ids=ids, sub_pre=subp, w_branch=a, c_branch=b)
    out["_obj"] = objs
    return out


# ----------------------------------------------------------------------------- C4: particle profiles
def read_positions(run_dir):
    """Comoving positions (N, 3) indexed by particle ID from <run>/snap_a1.0000.bin (COSMO3D1)."""
    p = os.path.join(run_dir, "snap_a1.0000.bin")
    raw = np.memmap(p, dtype=np.uint8, mode="r")
    assert bytes(raw[:8]) == b"COSMO3D1", p
    n = (len(raw) - 128) // 28
    ids = np.frombuffer(raw[128:128 + 4 * n], "<u4")
    pos = np.frombuffer(raw[128 + 4 * n:128 + 16 * n], "<f4").reshape(n, 3)
    out = np.empty((n, 3), np.float32)
    out[ids] = pos
    return out


class Grid:
    def __init__(self, pos, box, cell=0.5):
        self.box = box
        self.ng = max(int(box / cell), 1)
        self.cs = box / self.ng
        c = np.floor(pos / self.cs).astype(np.int64) % self.ng
        key = (c[:, 0] * self.ng + c[:, 1]) * self.ng + c[:, 2]
        self.order = np.argsort(key, kind="stable")
        ks = key[self.order]
        self.start = np.searchsorted(ks, np.arange(self.ng ** 3), "left")
        self.end = np.searchsorted(ks, np.arange(self.ng ** 3), "right")
        self.pos = pos

    def around(self, x, r):
        """Indices and separation vectors (minimum image) of particles within r of x."""
        nc = int(math.ceil(r / self.cs))
        i0 = np.floor(np.asarray(x) / self.cs).astype(np.int64)
        rng_ = np.arange(-nc, nc + 1)
        if 2 * nc + 1 >= self.ng:
            idx = np.arange(len(self.pos))
        else:
            parts = []
            for dx in rng_:
                for dy in rng_:
                    for dz in rng_:
                        cx, cy, cz = (i0[0] + dx) % self.ng, (i0[1] + dy) % self.ng, (i0[2] + dz) % self.ng
                        g = (cx * self.ng + cy) * self.ng + cz
                        if self.end[g] > self.start[g]:
                            parts.append(self.order[self.start[g]:self.end[g]])
            idx = np.concatenate(parts) if parts else np.zeros(0, np.int64)
        d = (self.pos[idx] - np.asarray(x, np.float32) + self.box / 2) % self.box - self.box / 2
        r2 = (d.astype(np.float64) ** 2).sum(1)
        k = r2 < r * r
        return idx[k], d[k].astype(np.float64), np.sqrt(r2[k])


def nfw_m(x):
    return np.log1p(x) - x / (1 + x)


def nfw_c_from_vratio(v2ratio):
    """c of an NFW halo with (V_max/V_200)^2 = v2ratio (bisection on log c in [1, 100])."""
    f = lambda c: 0.216217 * c / nfw_m(c) - v2ratio
    lo, hi = 2.1626, 100.0      # the relation is monotonic only for c > 2.163 (r_max < r200)
    if f(lo) > 0 or f(hi) < 0:
        return float("nan")
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return math.sqrt(lo * hi)


def nfw_c_from_rhalf(xh):
    """c of an NFW halo whose half-mass radius (of M200c) is xh r200c (bisection in [0.5, 200])."""
    if not (0 < xh < 1):
        return float("nan")
    f = lambda c: nfw_m(c * xh) / nfw_m(c) - 0.5      # increases with c at fixed xh
    lo, hi = 0.5, 200.0
    if f(lo) > 0 or f(hi) < 0:
        return float("nan")
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return math.sqrt(lo * hi)


def nfw_m200c_over_m200m(c, om):
    """M200c/M200m of an NFW halo of concentration c = r200c / r_s when 200m = 200 Om rho_c."""
    # y = r200m / r200c: m(c y) / m(c) / y^3 = om
    lo, hi = 1.0, 10.0
    for _ in range(80):
        y = 0.5 * (lo + hi)
        if nfw_m(c * y) / nfw_m(c) / y ** 3 > om:
            lo = y
        else:
            hi = y
    return float(nfw_m(c) / nfw_m(c * 0.5 * (lo + hi)))


def halo_props(G, gof, gid, x, r200c, m200c_cat, eps, omega_m):
    """Profile diagnostics of one halo about its catalogue centre (potential minimum)."""
    idx, d, r = G.around(x, max(1.5 * r200c, 1e-3))
    out = dict(n_in_1p5r200c=int(len(idx)))
    if len(idx) < 50:
        return out
    rs = np.sort(r)
    n200 = int((r < r200c).sum())
    out["m200c_recount_over_cat"] = n200 / m200c_cat if m200c_cat > 0 else None
    # circular velocity curve v^2 ~ N(<r)/r on radii from 3 eps to r200c
    rr = rs[(rs >= 3 * eps) & (rs <= r200c)]
    if len(rr) >= 20:
        nn = np.searchsorted(rs, rr, "right")
        v2 = nn / rr
        v2_200 = n200 / r200c
        out["vmax2_over_v200_2"] = float(v2.max() / v2_200)
        out["r_vmax_over_r200c"] = float(rr[np.argmax(v2)] / r200c)
        out["c_nfw_vmax"] = nfw_c_from_vratio(out["vmax2_over_v200_2"])
    # half-mass radius of M200c
    if n200 >= 20:
        out["r_half_over_r200c"] = float(rs[n200 // 2 - 1] / r200c)
        out["c_nfw_rhalf"] = nfw_c_from_rhalf(out["r_half_over_r200c"])
    # shape: second moments of particles inside r200c
    k = r < r200c
    if k.sum() >= 50:
        I = (d[k].T @ d[k]) / k.sum()
        ev = np.sort(np.linalg.eigvalsh(I))[::-1]
        out["b_over_a"] = float(math.sqrt(ev[1] / ev[0])); out["c_over_a"] = float(math.sqrt(ev[2] / ev[0]))
        out["T_triax"] = float((ev[0] - ev[1]) / (ev[0] - ev[2])) if ev[0] > ev[2] else None
    # centring: offset of the FoF centre of mass from the potential minimum; M200c about the CoM
    if gof is not None:
        mem = gof[idx] == gid
        if mem.sum() >= 20:
            com = d[mem].mean(0)
            out["offset_com_over_r200c"] = float(np.sqrt((com ** 2).sum()) / r200c)
            dd = d - com
            r_com = np.sqrt((dd ** 2).sum(1))
            # M200c about the CoM at the same mean density: find r with N(<r) / r^3 = n200 / r200c^3
            rc = np.sort(r_com)
            dens = np.arange(1, len(rc) + 1) / np.maximum(rc, 1e-9) ** 3
            target = n200 / r200c ** 3
            j = np.where(dens >= target)[0]
            out["m200c_about_com_over_cat"] = float((j.max() + 1) / max(n200, 1)) if len(j) else 0.0
            out["frac_fof_members_within_r200c"] = float((mem & (r < r200c)).sum() / max(n200, 1))
    return out


def m200c_diagnostics(P, cfg, run_dir_c, run_dir_w, pos_cache=None, label=""):
    """C4: per-object diagnostics of the M200c/FoF counter-shift on the FoF-window pairs."""
    C, W, iw, ic, mhm = P["C"], P["W"], P["iw"], P["ic"], P["mhm"]
    k = window_mask(W.h_nfof[iw], C.h_nfof[ic], mhm, cfg)
    a, b = iw[k], ic[k]
    u = P["patch_c"][b]
    rng = st4.rng_for(cfg.seed, f"c4|{label}|{mhm:g}")
    pos_cache = {} if pos_cache is None else pos_cache
    props = {}
    for tag, M, rows, rd in (("cdm", C, b, run_dir_c), ("wdm", W, a, run_dir_w)):
        if rd not in pos_cache:
            pos = read_positions(rd)
            try:
                gof = M.maps()[1]
            except Exception:
                gof = None
            pos_cache[rd] = (Grid(pos, M.box, cell=0.5), gof)
        G, gof = pos_cache[rd]
        eps = M.eps
        props[tag] = [halo_props(G, gof, int(g), M.h_pos[g], M.h_r200c[g], M.h_m200c[g], eps, M.omega_m) for g in rows]
    keys = sorted({kk for v in props.values() for p in v for kk in p})
    arr = {t: {kk: np.array([p.get(kk, np.nan) if p.get(kk) is not None else np.nan for p in props[t]], float) for kk in keys} for t in props}
    out = dict(n_pairs=int(len(a)))
    out["median"] = {t: {kk: (float(np.nanmedian(v)) if np.isfinite(v).any() else None) for kk, v in arr[t].items()} for t in arr}
    # concentration shift and predicted M200c/M200m double ratio from the NFW concentrations
    if "c_nfw_vmax" in arr["wdm"] and "c_nfw_vmax" in arr["cdm"]:
        out["shift_c_nfw_vmax"] = es.shift(arr["wdm"]["c_nfw_vmax"], arr["cdm"]["c_nfw_vmax"], rng, cfg.n_boot, u)
    cw, cc = arr["wdm"].get("c_nfw_rhalf"), arr["cdm"].get("c_nfw_rhalf")
    if cw is not None and cc is not None:
        out["shift_c_nfw_rhalf"] = es.shift(cw, cc, rng, cfg.n_boot, u)
        om = C.omega_m
        pw = np.array([nfw_m200c_over_m200m(x, om) if np.isfinite(x) else np.nan for x in cw])
        pc = np.array([nfw_m200c_over_m200m(x, om) if np.isfinite(x) else np.nan for x in cc])
        out["nfw_predicted_m200c_over_m200m_double_ratio"] = es.shift(pw, pc, rng, cfg.n_boot, u)
        out["measured_m200c_over_m200m_double_ratio"] = es.double_ratio(W.h_m200c[a], W.h_m200m[a], C.h_m200c[b], C.h_m200m[b], rng, cfg.n_boot, u)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["_obj"] = dict(units=u, shift_c_nfw_rhalf=np.log(cw / cc), nfw_predicted_m200c_over_m200m_double_ratio=np.log(pw / pc),
                               measured_m200c_over_m200m_double_ratio=np.log(W.h_m200c[a] / W.h_m200m[a]) - np.log(C.h_m200c[b] / C.h_m200m[b]),
                               shift_c_nfw_vmax=np.log(arr["wdm"]["c_nfw_vmax"] / arr["cdm"]["c_nfw_vmax"]) if "c_nfw_vmax" in arr["wdm"] else np.full(len(a), np.nan))
        # does the per-object M200c/FoF double ratio track the concentration ratio?
        lr = np.log(W.h_m200c[a] / W.h_nfof[a]) - np.log(C.h_m200c[b] / C.h_nfof[b])
        lc = np.log(cw / cc)
        ok = np.isfinite(lr) & np.isfinite(lc)
        if ok.sum() >= 10:
            out["spearman_lnDR_m200c_fof_vs_ln_c_rhalf_ratio"] = spearman(lr[ok], lc[ok])
    for q in ("r_half_over_r200c", "c_over_a", "b_over_a", "offset_com_over_r200c", "m200c_about_com_over_cat", "m200c_recount_over_cat", "frac_fof_members_within_r200c"):
        if q in arr["wdm"] and q in arr["cdm"]:
            out["shift_" + q] = es.shift(arr["wdm"][q], arr["cdm"][q], rng, cfg.n_boot, u)
    if "m200c_about_com_over_cat" in arr["wdm"]:
        # M200c/FoF double ratio when M200c is measured about the FoF centre of mass
        mw = arr["wdm"]["m200c_about_com_over_cat"] * W.h_m200c[a]
        mc = arr["cdm"]["m200c_about_com_over_cat"] * C.h_m200c[b]
        out["m200c_com_over_fof_double_ratio"] = es.double_ratio(mw, W.h_nfof[a], mc, C.h_nfof[b], rng, cfg.n_boot, u)
    return out


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    r = float(np.corrcoef(rx, ry)[0, 1])
    n = len(x)
    t = r * math.sqrt((n - 2) / max(1 - r * r, 1e-12))
    return dict(rho=r, n=int(n), p_normal_approx=2 * es.norm_sf(abs(t)) if n > 3 else None)

#!/usr/bin/env python
r"""Round-3 'resolution' stream (action list v52b items 3 and 9), subfind3d catalogues only.

split : inside vs outside r200c split of the subtracted satellite mass of the matched FoF-window central pairs
        (the pairs of Table 6) for 128^3/L20 seeds 42-46, 256^3/L40 and 256^3/L20, and the decomposition of the
        excl/incl double ratio into the part from satellites inside r200c and the part from satellites outside.
          clip  : bound satellite particles inside r200c of the group centre (the Section 6.7 / aperture_check.py
                  construction: incl_R - excl_R)
          whole : whole satellites (full bound mass) whose centre lies inside r200c (AHF-like, >= 20 particles by
                  construction of the finder)
fsub  : diagnose the change of the massive-CDM substructure fraction f_sub(mu >= 0.05) between 128^3 and 256^3/L20,
        seed 42, M_hm = 3000 (128^3 m_p) window: per-halo Lagrangian matching of the two CDM runs, inside/outside
        r200c split, FoF-mass changes, and the per-halo contributions.

    python resolution_split.py split|fsub|all [--root3d C:\cosmo-runs\exp-3d] [--out C:\cosmo-runs\analysis_v52\resolution]
"""
import argparse, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "v51"))
sys.path.insert(0, os.path.join(HERE, "..", "v3d"))
import numpy as np  # noqa: E402
from v51lib import d3, estimators as es  # noqa: E402
from v3dlib import io as io3  # noqa: E402

SUITES = {
    "128_L20": [(s, f"cdm_s{s}", f"wdm{m}_s{s}", m) for s in (42, 43, 44, 45, 46) for m in (300, 1000, 3000)],
    "256_L40": [(42, "cdm_L40", f"wdm{m}_L40", m) for m in (300, 1000, 3000)],
    "256_L20": [(42, "cdm_n256_v5", "wdm3000_n256_v5", 24000)],
}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def mind(d, box):
    return (d + box / 2) % box - box / 2


class Cache:
    def __init__(self, root):
        self.root, self.runs, self.pos, self.grid, self.maps = root, {}, {}, {}, {}

    def run(self, name):
        if name not in self.runs:
            self.runs[name] = io3.load(os.path.join(self.root, name, "finder"), name)
        return self.runs[name]

    def G(self, name):
        if name not in self.grid:
            M = self.run(name)
            self.grid[name] = d3.Grid(d3.read_positions(os.path.join(self.root, name)), M.box)
        return self.grid[name]

    def mp(self, name):
        if name not in self.maps:
            self.maps[name] = self.run(name).maps()
        return self.maps[name]

    def drop(self, keep=()):
        for d_ in (self.grid, self.maps):
            for k in list(d_):
                if k not in keep:
                    del d_[k]


def sat_split(M, gids, G=None, maps=None):
    """Per group in gids: total satellite bound mass, whole-satellite mass with centre inside r200c, clipped satellite
    particles inside r200c, and the satellite list (mass, r/r200c, r [Mpc/h])."""
    sat = (~M.s_cen) & (M.s_gid >= 0)
    sg, sn, sp = M.s_gid[sat], M.s_n[sat], M.s_pos[sat]
    order = np.argsort(sg, kind="stable")
    sg, sn, sp = sg[order], sn[order], sp[order]
    lo = np.searchsorted(sg, gids, "left"); hi = np.searchsorted(sg, gids, "right")
    out = dict(S_tot=np.zeros(len(gids)), S_in_whole=np.zeros(len(gids)), S_in_clip=np.full(len(gids), np.nan), sats=[])
    for i, g in enumerate(gids):
        m = sn[lo[i]:hi[i]]
        r = np.sqrt((mind(sp[lo[i]:hi[i]] - M.h_pos[g], M.box) ** 2).sum(1))
        rr = r / M.h_r200c[g] if M.h_r200c[g] > 0 else np.full(len(r), np.inf)
        out["S_tot"][i] = m.sum()
        out["S_in_whole"][i] = m[rr < 1].sum()
        out["sats"].append((m, rr, r))
        if G is not None:
            sub_of, grp_of = maps
            idx, _, _ = G.around(M.h_pos[g], M.h_r200c[g])
            incl_R = float(((grp_of[idx] == g) & (sub_of[idx] >= 0)).sum())
            excl_R = float((sub_of[idx] == M.h_central[g]).sum())
            out["S_in_clip"][i] = incl_R - excl_R
    return out


def pairs_for(cache, cname, wname, cfg):
    C, W = cache.run(cname), cache.run(wname)
    P = d3.prepare(C, W, cfg)
    iw, ic = P["iw"], P["ic"]
    k = d3.window_mask(W.h_nfof[iw], C.h_nfof[ic], W.mhm, cfg)
    return C, W, iw[k], ic[k], P["patch_c"][ic[k]]


def cmd_split(a, cache):
    cfg = d3.Cfg()
    res, lines = {}, []
    radial_edges = np.array([0, 0.5, 1.0, 1.5, 2.0, 3.0, np.inf])
    for suite, items in SUITES.items():
        res[suite] = {}
        for seed, cname, wname, mhm in items:
            C, W, aw, bc, u = pairs_for(cache, cname, wname, cfg)
            Gc, Gw = cache.G(cname), cache.G(wname)
            sc = sat_split(C, bc, Gc, cache.mp(cname))
            sw = sat_split(W, aw, Gw, cache.mp(wname))
            cache.drop(keep=(cname,))
            # consistency: catalogue incl - excl equals the summed satellite bound mass
            dc = np.abs((C.h_incl[bc] - C.h_excl[bc]) - sc["S_tot"]).max() if len(bc) else 0.0
            ic_, iw_ = C.h_incl[bc], W.h_incl[aw]
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = {}
                lr["full"] = np.log(1 - sw["S_tot"] / iw_) - np.log(1 - sc["S_tot"] / ic_)
                lr["in_whole"] = np.log(1 - sw["S_in_whole"] / iw_) - np.log(1 - sc["S_in_whole"] / ic_)
                lr["out_whole"] = np.log(1 - (sw["S_tot"] - sw["S_in_whole"]) / iw_) - np.log(1 - (sc["S_tot"] - sc["S_in_whole"]) / ic_)
                lr["in_clip_fullincl"] = np.log(1 - sw["S_in_clip"] / iw_) - np.log(1 - sc["S_in_clip"] / ic_)
                # fixed depth 15: only satellites >= M_hm/15 (own particles) subtracted
                T = mhm / 15.0
                def part(sp, inside):
                    return np.array([m[(m >= T * (1 - 1e-4)) & ((rr < 1) if inside else (rr >= 1))].sum() for m, rr, _ in sp["sats"]])
                Sic, Soc, Siw, Sow = part(sc, True), part(sc, False), part(sw, True), part(sw, False)
                lr["full_d15"] = np.log(1 - (Siw + Sow) / iw_) - np.log(1 - (Sic + Soc) / ic_)
                lr["in_whole_d15"] = np.log(1 - Siw / iw_) - np.log(1 - Sic / ic_)
                lr["out_whole_d15"] = np.log(1 - Sow / iw_) - np.log(1 - Soc / ic_)
                # excl/FoF native for reference (Table 6)
                lr["excl_over_fof"] = np.log(W.h_excl[aw] / C.h_excl[bc]) - np.log(W.h_nfof[aw] / C.h_nfof[bc])
            subs = dict(full=(sw["S_tot"] > 0) | (sc["S_tot"] > 0), in_whole=(sw["S_in_whole"] > 0) | (sc["S_in_whole"] > 0),
                        out_whole=(sw["S_tot"] > sw["S_in_whole"]) | (sc["S_tot"] > sc["S_in_whole"]),
                        in_clip_fullincl=(sw["S_in_clip"] > 0) | (sc["S_in_clip"] > 0),
                        excl_over_fof=(W.h_incl[aw] > W.h_excl[aw] + 1e-6) | (C.h_incl[bc] > C.h_excl[bc] + 1e-6),
                        full_d15=(Siw + Sow > 0) | (Sic + Soc > 0), in_whole_d15=(Siw > 0) | (Sic > 0), out_whole_d15=(Sow > 0) | (Soc > 0))
            # mass-weighted inside fractions (the Section 6.7 statistic is the clipped CDM one)
            tot_c, tot_w = sc["S_tot"].sum(), sw["S_tot"].sum()
            fr_d15 = float(Sic.sum() / (Sic + Soc).sum()) if (Sic + Soc).sum() else None
            fr = dict(cdm_whole_depth15=fr_d15, cdm_clip=float(np.nansum(sc["S_in_clip"]) / tot_c) if tot_c else None,
                      cdm_whole=float(sc["S_in_whole"].sum() / tot_c) if tot_c else None,
                      wdm_clip=float(np.nansum(sw["S_in_clip"]) / tot_w) if tot_w else None,
                      wdm_whole=float(sw["S_in_whole"].sum() / tot_w) if tot_w else None)
            # radial distribution of CDM subtracted mass (whole satellites, by centre distance / r200c), and
            # mass-weighted median distance of the CDM satellites outside r200c
            m_all = np.concatenate([s[0] for s in sc["sats"]]) if sc["sats"] else np.zeros(0)
            rr_all = np.concatenate([s[1] for s in sc["sats"]]) if sc["sats"] else np.zeros(0)
            r_all = np.concatenate([s[2] for s in sc["sats"]]) if sc["sats"] else np.zeros(0)
            hist = np.histogram(rr_all, radial_edges, weights=m_all)[0] / max(m_all.sum(), 1)
            out_k = rr_all >= 1
            wmed = lambda x, w: float(x[np.argsort(x)][np.searchsorted(np.cumsum(w[np.argsort(x)]), 0.5 * w.sum())]) if w.sum() else None
            # bootstrap of the clipped CDM inside fraction over blocks (ratio of sums)
            rng = np.random.default_rng(seed * 1000 + int(mhm))
            uu, inv = np.unique(u, return_inverse=True)
            bs = []
            for _ in range(1000):
                cnt = np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv]
                den = (cnt * sc["S_tot"]).sum()
                if den > 0:
                    bs.append((cnt * np.nan_to_num(sc["S_in_clip"])).sum() / den)
            cell = dict(seed=seed, cdm=cname, wdm=wname, M_hm=mhm, n_pairs=int(len(aw)), max_abs_incl_minus_excl_minus_Ssat=float(dc),
                        S_tot_cdm=float(tot_c), S_tot_wdm=float(tot_w), inside_frac=fr,
                        inside_frac_cdm_clip_block16_84=[float(x) for x in np.percentile(bs, [16, 84])] if bs else None,
                        cdm_radial_massfrac={f"{radial_edges[i]:g}-{radial_edges[i + 1]:g}": float(hist[i]) for i in range(len(hist))},
                        cdm_outside_wmed_r_over_r200c=wmed(rr_all[out_k], m_all[out_k]),
                        cdm_outside_wmed_r_Mpch=wmed(r_all[out_k], m_all[out_k]),
                        cdm_r200c_median_Mpch=float(np.median(C.h_r200c[bc])) if len(bc) else None,
                        mean_ln={k: float(np.nanmean(v)) for k, v in lr.items()})
            cell["_lr"], cell["_u"], cell["_sub"] = lr, u, subs
            res[suite][f"s{seed}_{mhm}"] = cell
            print(f"{suite} s{seed} M_hm {mhm}: n={len(aw)} inside(cdm clip/whole)={fr['cdm_clip']:.3f}/{fr['cdm_whole']:.3f} "
                  f"wdm {fr['wdm_clip']} / {fr['wdm_whole']}  mean ln full {cell['mean_ln']['full']:.4f} in {cell['mean_ln']['in_whole']:.4f} "
                  f"out {cell['mean_ln']['out_whole']:.4f}  chk {dc:.2g}", flush=True)
        cache.drop()
    # pooled / per-M_hm summaries with the Table 6 estimator
    summ = {}
    for suite in res:
        by_m = {}
        for key, c in res[suite].items():
            by_m.setdefault(c["M_hm"], []).append(c)
        for mhm, cells in sorted(by_m.items()):
            s = dict(n_pairs=sum(c["n_pairs"] for c in cells), n_cells=len(cells))
            for kind in ("cdm_clip", "cdm_whole", "wdm_clip", "wdm_whole"):
                v = [c["inside_frac"][kind] for c in cells if c["inside_frac"][kind] is not None]
                s[f"inside_{kind}_cells"] = v
            s["inside_cdm_clip_pooled_massweighted"] = float(sum(np.nansum(c["inside_frac"]["cdm_clip"] * c["S_tot_cdm"]) for c in cells) /
                                                             sum(c["S_tot_cdm"] for c in cells))
            s["inside_cdm_whole_pooled_massweighted"] = float(sum(c["inside_frac"]["cdm_whole"] * c["S_tot_cdm"] for c in cells) /
                                                              sum(c["S_tot_cdm"] for c in cells))
            for q in ("full", "in_whole", "out_whole", "in_clip_fullincl", "excl_over_fof", "full_d15", "in_whole_d15", "out_whole_d15"):
                d = es.combined_median([(c["_lr"][q], c["_u"], c["_sub"][q]) for c in cells], None, 2000)
                s[q] = {k: d.get(k) for k in ("ratio", "lo", "hi", "gmean", "gmean_lo", "gmean_hi", "mean_ln", "p_sub", "cond_mean_ln", "n")}
            s["share_of_mean_ln_inside"] = s["in_whole"]["mean_ln"] / s["full"]["mean_ln"] if s["full"]["mean_ln"] else None
            s["share_of_mean_ln_inside_depth15"] = s["in_whole_d15"]["mean_ln"] / s["full_d15"]["mean_ln"] if s["full_d15"]["mean_ln"] else None
            s["inside_cdm_whole_depth15_cells"] = [c["inside_frac"]["cdm_whole_depth15"] for c in cells]
            summ[f"{suite}|{mhm}"] = s
    return res, summ


def lagr_owner(M, ids_sel_groups, maps):
    """For each group of M (ids_sel_groups), its member particle IDs."""
    _, grp_of = maps
    return grp_of


def cmd_fsub(a, cache):
    """128^3 seed 42 vs 256^3/L20, M_hm = 3000 (128^3 units)."""
    cfg = d3.Cfg()
    out = {}
    C1, W1, aw1, bc1, _ = pairs_for(cache, "cdm_s42", "wdm3000_s42", cfg)
    C2, W2, aw2, bc2, _ = pairs_for(cache, "cdm_n256_v5", "wdm3000_n256_v5", cfg)
    f8 = 8.0  # 256^3 particles per 128^3 particle
    _, g1 = cache.mp("cdm_s42")
    _, g2 = cache.mp("cdm_n256_v5")
    n1, n2 = C1.n_side, C2.n_side

    def fsub_mu(M, gids, mu, inside=None):
        s = sat_split(M, gids)
        f = np.zeros(len(gids))
        for i, (m, rr, _) in enumerate(s["sats"]):
            k = m >= mu * M.h_nfof[gids[i]]
            if inside is True:
                k &= rr < 1
            elif inside is False:
                k &= rr >= 1
            f[i] = m[k].sum() / M.h_nfof[gids[i]]
        return f, s

    res = {}
    for lab, M, gids in (("128", C1, bc1), ("256", C2, bc2)):
        r = {}
        for mu in (0.002, 0.005, 0.02, 0.05):
            f, _ = fsub_mu(M, gids, mu)
            fi, _ = fsub_mu(M, gids, mu, True)
            fo, _ = fsub_mu(M, gids, mu, False)
            r[f"mu_{mu:g}"] = dict(mean=float(f.mean()), mean_inside_r200c=float(fi.mean()), mean_outside_r200c=float(fo.mean()),
                                   frac_zero=float((f == 0).mean()), n_nonzero=int((f > 0).sum()), n=int(len(f)))
        # fixed absolute satellite mass threshold (in 128^3 particles): >= 160 m_p(128)
        s = sat_split(M, gids)
        scale = 1.0 if lab == "128" else f8
        fa = np.array([m[m >= 160 * scale].sum() / M.h_nfof[g] for (m, _, _), g in zip(s["sats"], gids)])
        r["abs_ge_160mp128"] = dict(mean=float(fa.mean()), frac_zero=float((fa == 0).mean()))
        # f_sub normalised by M200c instead of FoF (mu >= 0.05 of FoF)
        f05, _ = fsub_mu(M, gids, 0.05)
        r["mu_0.05_per_M200c_mean"] = float((f05 * M.h_nfof[gids] / M.h_m200c[gids]).mean())
        r["fof_window_median_mass_128mp"] = float(np.median(M.h_nfof[gids]) / scale)
        res[lab] = r
    out["window_fsub"] = res

    # Lagrangian matching of window CDM groups 128 -> 256: the 256^3 lattice point (2i, 2j, 2k) of every 128^3 member
    def lattice(ids, n):
        return ids % n, (ids // n) % n, ids // (n * n)

    def to256(ids128):
        i, j, k = lattice(ids128, n1)
        return (2 * i) + n2 * ((2 * j) + n2 * (2 * k))

    ids_by_g1 = {}
    order1 = np.argsort(g1, kind="stable"); gs1 = g1[order1]
    for g in bc1:
        ids_by_g1[g] = order1[np.searchsorted(gs1, g, "left"):np.searchsorted(gs1, g, "right")]
    order2 = np.argsort(g2, kind="stable"); gs2 = g2[order2]

    def members2(g):
        return order2[np.searchsorted(gs2, g, "left"):np.searchsorted(gs2, g, "right")]

    win2 = set(int(x) for x in bc2)
    rows = []
    s1 = sat_split(C1, bc1)
    for i, g in enumerate(bc1):
        ids = ids_by_g1[g]
        tgt = g2[to256(ids)]
        tgt = tgt[tgt >= 0]
        if len(tgt) == 0:
            rows.append(dict(g128=int(g), g256=None)); continue
        vals, cnt = np.unique(tgt, return_counts=True)
        gm = int(vals[np.argmax(cnt)])
        frac_in = float(cnt.max() / len(ids))
        # reverse: share of the 256 group's members whose 128 lattice parent (i//2...) belongs to g
        m2 = members2(gm)
        i2, j2, k2 = lattice(m2, n2)
        par = (i2 // 2) + n1 * ((j2 // 2) + n1 * (k2 // 2))
        rev = float((g1[par] == g).mean())
        # where did the 128 group's other members go (other 256 groups with >= 5% of them)
        others = [(int(v), float(c / len(ids))) for v, c in zip(vals, cnt) if v != gm and c / len(ids) >= 0.05]
        m128, rr128, _ = s1["sats"][i]
        big128 = [(float(m), float(r)) for m, r in zip(m128, rr128) if m >= 0.05 * C1.h_nfof[g]]
        s2 = sat_split(C2, np.array([gm]))
        m256, rr256, _ = s2["sats"][0]
        big256 = [(float(m / f8), float(r)) for m, r in zip(m256, rr256) if m >= 0.05 * C2.h_nfof[gm]]
        rows.append(dict(g128=int(g), g256=gm, in_256_window=gm in win2, frac_128_members_in_g256=frac_in, frac_g256_members_from_g128=rev,
                         fof128=float(C1.h_nfof[g]), fof256_in128mp=float(C2.h_nfof[gm] / f8), m200c128=float(C1.h_m200c[g]),
                         m200c256_in128mp=float(C2.h_m200c[gm] / f8), r200c128=float(C1.h_r200c[g]), r200c256=float(C2.h_r200c[gm]),
                         fsub05_128=float(sum(m for m, _ in big128) / C1.h_nfof[g]),
                         fsub05_256=float(sum(m for m, _ in big256) * f8 / C2.h_nfof[gm]),
                         Ssat128_frac=float(m128.sum() / C1.h_nfof[g]), Ssat256_frac=float(m256.sum() / C2.h_nfof[gm]),
                         big_sats_128=big128, big_sats_256=big256, other_256_groups=others,
                         other_256_groups_fof_in128mp=[float(C2.h_nfof[v] / f8) for v, _ in others]))
    out["match_128_to_256"] = rows
    # 256 window groups that are not the match of any 128 window group
    matched = set(r["g256"] for r in rows if r.get("g256") is not None)
    s2w = sat_split(C2, bc2)
    extra = []
    for i, g in enumerate(bc2):
        if int(g) in matched:
            continue
        m256, rr256, _ = s2w["sats"][i]
        extra.append(dict(g256=int(g), fof256_in128mp=float(C2.h_nfof[g] / f8),
                          fsub05_256=float(m256[m256 >= 0.05 * C2.h_nfof[g]].sum() / C2.h_nfof[g])))
    out["unmatched_256_window"] = extra
    # contributions to the mean
    f128 = np.array([r.get("fsub05_128", 0.0) for r in rows])
    # exact decomposition of the change of the window mean, for every mu: (A) 128 window -> (B) same 27 haloes measured
    # at 256 -> (C) the subset of (B) that is in the 256 window -> (D) the 256 window (C plus 256-only window haloes)
    dec = {}
    g256_of = np.array([r["g256"] for r in rows])
    inwin = np.array([bool(r["in_256_window"]) for r in rows])
    for mu in (0.005, 0.02, 0.05):
        f1, _ = fsub_mu(C1, bc1, mu)
        f2m, _ = fsub_mu(C2, g256_of, mu)
        f2w, _ = fsub_mu(C2, bc2, mu)
        f1i, _ = fsub_mu(C1, bc1, mu, True); f2mi, _ = fsub_mu(C2, g256_of, mu, True)
        dec[f"mu_{mu:g}"] = dict(A_128_window=float(f1.mean()), B_same_haloes_at_256=float(f2m.mean()),
                                 A_inside_r200c=float(f1i.mean()), B_inside_r200c=float(f2mi.mean()),
                                 A_on_haloes_kept_in_256_window=float(f1[inwin].mean()), C_kept_at_256=float(f2m[inwin].mean()),
                                 A_on_haloes_lost_from_256_window=[float(x) for x in f1[~inwin]],
                                 D_256_window=float(f2w.mean()),
                                 per_halo_change_128_minus_256=[(int(g), float(x), float(y)) for g, x, y in zip(bc1, f1, f2m) if abs(x - y) > 0.02])
    out["decomposition"] = dec
    out["summary"] = dict(n128=len(bc1), n256=len(bc2), n_matched=int(sum(r.get("g256") is not None for r in rows)),
                          n_matched_in_256_window=int(sum(bool(r.get("in_256_window")) for r in rows)),
                          mean_fsub05_128=float(f128.mean()),
                          mean_fsub05_256_on_matched=float(np.mean([r["fsub05_256"] for r in rows if r.get("g256") is not None])),
                          n_nonzero_128=int((f128 > 0).sum()))
    return out


def cmd_common(a, cache):
    """Inner/outer decomposition of excl/incl (native and depth 15) for 128^3 seed 42 and 256^3/L20 restricted to the
    CDM haloes common to both pair samples (Lagrangian match of fsub_diag.json)."""
    cfg = d3.Cfg()
    fd = json.load(open(os.path.join(a.out, "fsub_diag.json")))
    keep128 = {r["g128"] for r in fd["match_128_to_256"] if r.get("in_256_window")}
    keep256 = {r["g256"] for r in fd["match_128_to_256"] if r.get("in_256_window")}
    out = {}
    for lab, cname, wname, mhm, keep in (("128_s42", "cdm_s42", "wdm3000_s42", 3000, keep128),
                                          ("256_L20", "cdm_n256_v5", "wdm3000_n256_v5", 24000, keep256)):
        C, W, aw, bc, u = pairs_for(cache, cname, wname, cfg)
        for sel_name, sel in (("all", np.ones(len(bc), bool)), ("common", np.array([int(g) in keep for g in bc]))):
            A, B, U = aw[sel], bc[sel], u[sel]
            sc, sw = sat_split(C, B), sat_split(W, A)
            T = mhm / 15.0
            def part(sp, inside, thr):
                return np.array([m[(m >= thr * (1 - 1e-4)) & ((rr < 1) if inside else (rr >= 1))].sum() for m, rr, _ in sp["sats"]])
            r = {}
            for dn, thr in (("native", 0.0), ("d15", T)):
                Sic, Soc, Siw, Sow = part(sc, True, thr), part(sc, False, thr), part(sw, True, thr), part(sw, False, thr)
                ic_, iw_ = C.h_incl[B], W.h_incl[A]
                lr_f = np.log(1 - (Siw + Sow) / iw_) - np.log(1 - (Sic + Soc) / ic_)
                lr_i = np.log(1 - Siw / iw_) - np.log(1 - Sic / ic_)
                lr_o = np.log(1 - Sow / iw_) - np.log(1 - Soc / ic_)
                r[dn] = dict(n=int(len(B)), gmean_full=float(np.exp(lr_f.mean())), gmean_inside=float(np.exp(lr_i.mean())),
                             gmean_outside=float(np.exp(lr_o.mean())), cdm_inside_massfrac=float(Sic.sum() / max((Sic + Soc).sum(), 1)),
                             cdm_sat_massfrac_inside_mean=float((Sic / C.h_nfof[B]).mean()), cdm_sat_massfrac_outside_mean=float((Soc / C.h_nfof[B]).mean()))
            r["excl_over_fof_gmean"] = float(np.exp(np.mean(np.log(W.h_excl[A] / C.h_excl[B]) - np.log(W.h_nfof[A] / C.h_nfof[B]))))
            r["excl_over_fof_median"] = float(np.exp(np.median(np.log(W.h_excl[A] / C.h_excl[B]) - np.log(W.h_nfof[A] / C.h_nfof[B]))))
            out[f"{lab}|{sel_name}"] = r
            print(lab, sel_name, json.dumps(r))
        cache.drop()
    json.dump(out, open(os.path.join(a.out, "common_haloes_split.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("split", "fsub", "common", "all"))
    ap.add_argument("--root3d", default=r"C:\cosmo-runs\exp-3d")
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52\resolution")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = Cache(a.root3d)
    if a.cmd in ("fsub", "all"):
        r = cmd_fsub(a, cache)
        json.dump(jsonable(r), open(os.path.join(a.out, "fsub_diag.json"), "w"), indent=1)
        print(json.dumps(jsonable(r["window_fsub"]), indent=1))
        print(json.dumps(jsonable(r["summary"]), indent=1))
        cache.drop()
    if a.cmd in ("common", "all"):
        cmd_common(a, cache)
    if a.cmd in ("split", "all"):
        res, summ = cmd_split(a, cache)
        json.dump(jsonable(dict(cells=res, summary=summ)), open(os.path.join(a.out, "inner_outer_split.json"), "w"), indent=1)
        for k, s in summ.items():
            print(k, json.dumps(jsonable({kk: s[kk] for kk in s if not kk.endswith("_cells")})))


if __name__ == "__main__":
    main()

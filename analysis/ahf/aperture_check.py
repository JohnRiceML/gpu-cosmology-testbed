#!/usr/bin/env python
r"""Aperture-matched comparison of subfind3d and AHF exclusive-over-inclusive double ratios
(paper v5.2 Section 6.7, Table 8), on the same FoF-window central pairs as ahf_crosscheck.py.

Estimators (excl / incl per object; double ratio WDM/CDM per pair; S = sphere of radius r200c about
the subfind3d group centre, which is the central subhalo's centre):
  sf_full          whole FoF group: subfind3d central exclusive / all bound particles of the group
  sf_r200c         [v5.2, kept unchanged] particle-clipped: incl = group-bound particles in S,
                   excl = central-subhalo particles in S. Any satellite particle inside S counts as
                   substructure, however few and wherever the satellite's centre is.
  sf_r200c_whole   [round 3] whole-subhalo: a satellite is subtracted only if its centre lies in S
                   and it has >= T bound particles (T = 20 = AHF NminPerHalo, or M_hm/R at depth R);
                   its FULL bound mass is subtracted. incl = group-bound particles in S plus the parts
                   of the subtracted satellites outside S; excl = incl - subtracted satellites.
                   Satellites that fail the cut are counted with the central (as AHF counts particles
                   that are in no >= 20-particle subhalo with its host).
  sf_r200c_cclip   [round 3] AHF-like boundary: same selection (centre in S, >= T bound particles),
                   but only the selected satellites' particles inside S are subtracted; incl =
                   group-bound particles in S. This is what AHF does: its host particle list stops at
                   r200c, and its exclusive mass is that list minus the members of direct subhaloes.
  sf_r200c_in20    [round 3] R4's variant: no centre condition, a satellite is subtracted (clipped) if
                   it has >= T bound particles inside S.
  ahf              AHF host npart (inclusive) and host minus direct subhaloes with npart >= T.

subfind3d's own n_min is 20 bound particles, so the >= 20 cut on full bound mass is automatic for
subfind3d satellites; the cut that changes anything at native depth is the centre condition
(and, for sf_r200c_in20, the >= 20 particles inside S).

Also written: fixed-depth versions of every estimator (T = M_hm/15, M_hm/5 where >= 20, and 50);
Spearman rank correlations with within-seed pair permutation, within-seed 4^3-block permutation,
hierarchical bootstrap intervals, tie-free and both-detect subsets and a partial correlation at
fixed ln M_FoF(CDM); and a particle-level accounting of the AHF vs subfind3d subtracted mass inside
r200c (finder-gap diagnostics, item 3 of action_list_v52b).

    python aperture_check.py [--ahf D:\cargo-target\tmp\ahf\npz] [--out D:\cargo-target\tmp\ahf\out]
                             [--out2 C:\cosmo-runs\analysis_v52\ahf_aperture]

Round 4 (referee R1 major 1, verifier D3/D4), additive -- every earlier output key is unchanged:
  - gap accounting stores each AHF direct subhalo's in-host particle count and the DEDUPLICATED in-host
    subtracted particles per owner class (central / sat_cin / sat_cout / other / unbound), so the share of
    AHF's subtracted mass carried by each class is computed on one basis (totals.ahf_sub_inhost_<class>);
  - AHF fixed-depth variants: ahf_inhost (threshold on the subhalo's particles inside the AHF host),
    ahf_cin (only direct subhaloes whose centre lies inside the AHF host's r200c, from M200c), ahf_cin_inhost
    (both), and ahf_x1.5 (threshold scaled by 1.5, the median AHF/subfind3d mass ratio of common subhaloes).
"""
import argparse, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import ahf_crosscheck as X  # noqa: E402
from v51lib import d3, estimators as es  # noqa: E402
from v3dlib import io as io3  # noqa: E402

TOL = 1 - 1e-4      # catalogue masses are rounded (20 m_p -> 19.99999)
RHO_C = 2.775e11    # critical density, h^2 M_sun / Mpc^3 (AHF mhalo in M_sun/h, positions in Mpc/h)
AHF_VARIANTS = ("ahf_inhost", "ahf_cin", "ahf_cin_inhost", "ahf_x1.5")


def ahf_variant_excl(A, M, qa, groups, thresholds):
    """Round 4: AHF exclusive mass with alternative subhalo selections, per subfind3d group g (NaN elsewhere).
    inhost: kids with >= T of their particles in the host list; cin: kids whose centre is inside the host's
    r200c; cin_inhost: both; x1.5: kids with npart >= 1.5 T. All kids are AHF direct subhaloes of the host
    central; the subtracted set is always intersected with the host's particle list (as for 'ahf')."""
    ng = len(M.h_nfof)
    out = {f"{v}_{t:g}": np.full(ng, np.nan) for v in AHF_VARIANTS for t in thresholds}
    for g in np.unique(groups):
        i = int(qa["row"][g])
        if i < 0:
            continue
        host = A.members(i)
        r200 = (A.mhalo[i] / (4.0 / 3.0 * math.pi * 200.0 * RHO_C)) ** (1.0 / 3.0)
        kids = A.kids.get(i, [])
        mem = [A.members(k) for k in kids]
        inh = np.array([np.isin(m_, host).sum() for m_ in mem], float)
        npk = np.array([A.npart[k] for k in kids], float)
        if kids:
            dv = (A.pos[kids] - A.pos[i] + M.box / 2) % M.box - M.box / 2
            cin = np.sqrt((dv ** 2).sum(1)) < r200
        else:
            cin = np.zeros(0, bool)
        for t in thresholds:
            sels = {"ahf_inhost": inh >= t, "ahf_cin": cin & (npk >= t), "ahf_cin_inhost": cin & (inh >= t), "ahf_x1.5": npk >= 1.5 * t}
            for v, sel in sels.items():
                if sel.any():
                    sid = np.unique(np.concatenate([mem[j] for j in np.where(sel)[0]]))
                    out[f"{v}_{t:g}"][g] = float(len(host) - np.isin(host, sid).sum())
                else:
                    out[f"{v}_{t:g}"][g] = float(len(host))
    return out


def aperture_masses(M, run_dir, groups):
    """v5.2 particle-clipped estimator (unchanged)."""
    sub_of, grp_of = M.maps()
    G = d3.Grid(d3.read_positions(run_dir), M.box)
    excl = np.full(len(M.h_nfof), np.nan)
    incl = np.full(len(M.h_nfof), np.nan)
    for g in np.unique(groups):
        idx, _, _ = G.around(M.h_pos[g], M.h_r200c[g])
        incl[g] = float(((grp_of[idx] == g) & (sub_of[idx] >= 0)).sum())
        cs = M.h_central[g]
        excl[g] = float((sub_of[idx] == cs).sum()) if cs >= 0 else np.nan
    return excl, incl


def sphere_quantities(M, G, sub_of, grp_of, groups, thresholds):
    """Whole-subhalo / centre-selected estimators inside r200c, per group (NaN elsewhere).
    Also returns, per group, the selected satellites (T = 20) and the in-sphere particle IDs."""
    ng = len(M.h_nfof)
    sats_of = {}
    for s in np.where(~M.s_cen & (M.s_gid >= 0))[0]:
        sats_of.setdefault(int(M.s_gid[s]), []).append(s)
    nan = lambda: np.full(ng, np.nan)
    q = dict(incl_R=nan(), cen_R=nan())
    for t in thresholds:
        for k in ("whole_excl", "whole_incl", "cclip_excl", "in_excl"):
            q[f"{k}_{t:g}"] = nan()
    det = {}
    for g in np.unique(groups):
        R, c = M.h_r200c[g], M.h_pos[g]
        idx, _, _ = G.around(c, R)
        so, go = sub_of[idx], grp_of[idx]
        mine = (go == g) & (so >= 0)
        incl = float(mine.sum())
        cs = int(M.h_central[g])
        q["incl_R"][g] = incl
        q["cen_R"][g] = float((so == cs).sum())
        sats = np.array(sats_of.get(int(g), []), np.int64)
        if len(sats):
            u, cnt = np.unique(so[mine & (so != cs)], return_counts=True)
            n_in = np.zeros(len(sats))
            pos = {int(s): i for i, s in enumerate(sats)}
            for s_, c_ in zip(u, cnt):
                n_in[pos[int(s_)]] = c_
            dv = (M.s_pos[sats] - c + M.box / 2) % M.box - M.box / 2
            dist = np.sqrt((dv ** 2).sum(1))
            cin = dist < R
            sn = M.s_n[sats].astype(float)
        else:
            n_in = sn = dist = np.zeros(0); cin = np.zeros(0, bool)
        for t in thresholds:
            sel = cin & (sn >= t * TOL)
            q[f"cclip_excl_{t:g}"][g] = incl - n_in[sel].sum()
            q[f"whole_excl_{t:g}"][g] = incl - n_in[sel].sum()
            q[f"whole_incl_{t:g}"][g] = incl + (sn - n_in)[sel].sum()
            q[f"in_excl_{t:g}"][g] = incl - n_in[n_in >= t * TOL].sum()
        det[int(g)] = dict(sats=sats, n_in=n_in, s_n=sn, dist_over_R=dist / R if len(sats) else dist, cin=cin,
                           ids_R=idx[mine], so_R=so[mine])
    return q, det


# ----------------------------------------------------------------------------- finder-gap accounting
def gap_accounting(A, qa, M, sub_of, det, groups):
    """Particle-level comparison, inside r200c, of what AHF subtracts (host members in direct
    subhaloes with npart >= 20) and what subfind3d subtracts (sf_r200c_cclip, T = 20: in-sphere
    particles of satellites whose centre is in the sphere). Totals over the given groups, in particles."""
    tot = dict(n_groups=0, ahf_incl=0, sf_incl_R=0, ahf_sub=0, sf_sub=0, both=0,
               ahf_only_sf_central=0, ahf_only_sf_sat_centre_out=0, ahf_only_sf_other=0,
               sf_only_ahf_host_excl=0, sf_only_not_in_ahf_host=0,
               n_ahf_subs=0, n_sf_subs=0, n_groups_ahf_sub=0, n_groups_sf_sub=0)
    ahf_sizes, sf_sizes, ahf_in, sf_in, matched = [], [], [], [], []
    for g in np.unique(groups):
        i = qa["row"][g]
        if i < 0:
            continue
        d = det[int(g)]
        host = A.members(i)
        kids = [k for k in A.kids.get(i, []) if A.npart[k] >= 20]
        ksets = [A.members(k) for k in kids]
        a_sub = np.unique(np.concatenate(ksets)) if ksets else np.zeros(0, np.int64)
        a_sub = np.intersect1d(a_sub, host, assume_unique=False)          # what AHF subtracts
        cs = int(M.h_central[g])
        selm = np.isin(d["so_R"], d["sats"][d["cin"] & (d["s_n"] >= 20 * TOL)])
        s_sub = d["ids_R"][selm]                                            # what sf_r200c_cclip subtracts
        both = np.intersect1d(a_sub, s_sub, assume_unique=True)
        a_only = np.setdiff1d(a_sub, s_sub, assume_unique=True)
        s_only = np.setdiff1d(s_sub, a_sub, assume_unique=True)
        so_a = sub_of[a_only]
        sat_cout = np.isin(so_a, d["sats"][~d["cin"]]) if len(d["sats"]) else np.zeros(len(so_a), bool)
        tot["n_groups"] += 1
        tot["ahf_incl"] += len(host); tot["sf_incl_R"] += len(d["ids_R"])
        tot["ahf_sub"] += len(a_sub); tot["sf_sub"] += len(s_sub); tot["both"] += len(both)
        tot["ahf_only_sf_central"] += int((so_a == cs).sum())
        tot["ahf_only_sf_sat_centre_out"] += int(sat_cout.sum())
        tot["ahf_only_sf_other"] += int(((so_a != cs) & ~sat_cout).sum())
        in_host = np.isin(s_only, host)
        tot["sf_only_ahf_host_excl"] += int(in_host.sum())
        tot["sf_only_not_in_ahf_host"] += int((~in_host).sum())
        tot["n_ahf_subs"] += len(kids)
        nsel = int((d["cin"] & (d["s_n"] >= 20 * TOL)).sum())
        tot["n_sf_subs"] += nsel
        tot["n_groups_ahf_sub"] += int(len(a_sub) > 0); tot["n_groups_sf_sub"] += int(len(s_sub) > 0)
        hostset = host
        cls_sets = {}
        for k, ks in zip(kids, ksets):
            ahf_sizes.append(int(A.npart[k])); ahf_in.append(int(np.isin(ks, hostset).sum()))
            # matched subfind3d owner (majority of the AHF subhalo's particles)
            o = sub_of[ks]; o = o[o >= 0]
            if o.size:
                v, c = np.unique(o, return_counts=True)
                s = int(v[np.argmax(c)])
                kind = "central" if s == cs else ("sat_cin" if s in set(d["sats"][d["cin"]].tolist()) else
                                                  ("sat_cout" if s in set(d["sats"].tolist()) else "other"))
                matched.append((int(A.npart[k]), float(M.s_n[s]), kind, float(c.max()) / len(ks), ahf_in[-1]))
            else:
                kind = "unbound"
                matched.append((int(A.npart[k]), float("nan"), "unbound", 0.0, ahf_in[-1]))
            cls_sets.setdefault(kind, []).append(np.intersect1d(ks, hostset))
        seen = np.zeros(0, np.int64)
        for kind in ("central", "sat_cin", "sat_cout", "other", "unbound"):          # dedup within class, and a
            if kind not in cls_sets:                                                # priority split across classes
                continue
            u_ = np.unique(np.concatenate(cls_sets[kind]))
            tot["ahf_sub_inhost_" + kind] = tot.get("ahf_sub_inhost_" + kind, 0) + int(len(u_))
            first = np.setdiff1d(u_, seen, assume_unique=True)
            tot["ahf_sub_inhost_excl_prior_" + kind] = tot.get("ahf_sub_inhost_excl_prior_" + kind, 0) + int(len(first))
            seen = np.union1d(seen, u_)
        for s_, sn_, ni_, ci_ in zip(d["sats"], d["s_n"], d["n_in"], d["cin"]):
            if ci_ and sn_ >= 20 * TOL:
                sf_sizes.append(float(sn_)); sf_in.append(float(ni_))
    return tot, dict(ahf_npart=ahf_sizes, ahf_in_host=ahf_in, sf_s_n=sf_sizes, sf_n_in=sf_in, ahf_match=matched)


# ----------------------------------------------------------------------------- rank statistics
def _rank(x):
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[o]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return r


def _rank_fast(x):
    """average ranks (ties averaged), vectorised"""
    o = np.argsort(x, kind="mergesort")
    xs = x[o]
    b = np.r_[True, xs[1:] != xs[:-1]]
    gid = np.cumsum(b) - 1
    first = np.flatnonzero(b)
    last = np.r_[first[1:], len(xs)] - 1
    r = np.empty(len(x))
    r[o] = 0.5 * (first + last)[gid]
    return r


def _rho(x, y):
    rx, ry = _rank_fast(x), _rank_fast(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def spearman_perm(x, y, n_perm=20000, seed=0):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 6:
        return dict(rho=float("nan"), p_perm=float("nan"), n=int(len(x)))
    rx, ry = _rank(x), _rank(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if den == 0:
        return dict(rho=float("nan"), p_perm=float("nan"), n=int(len(x)))
    rho = float((rx * ry).sum() / den)
    rng = np.random.default_rng(seed)
    perm = np.array([abs((rx * ry[rng.permutation(len(ry))]).sum() / den) for _ in range(n_perm)])
    return dict(rho=rho, p_perm=float((1 + (perm >= abs(rho) - 1e-12).sum()) / (n_perm + 1)), n=int(len(x)))


def spearman_perm_strat(xs, ys, n_perm=20000, seed=0):
    """Pooled Spearman over seeds; permutation of pairs within each seed (stratified)."""
    X_, Y_ = [], []
    for x, y in zip(xs, ys):
        ok = np.isfinite(x) & np.isfinite(y)
        X_.append(x[ok]); Y_.append(y[ok])
    x, y = np.concatenate(X_), np.concatenate(Y_)
    rx, ry = _rank(x), _rank(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    rho = float((rx * ry).sum() / den)
    offs = np.cumsum([0] + [len(v) for v in X_])
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        ryp = ry.copy()
        for i in range(len(X_)):
            s = slice(offs[i], offs[i + 1])
            ryp[s] = ryp[s][rng.permutation(offs[i + 1] - offs[i])]
        cnt += abs((rx * ryp).sum() / den) >= abs(rho) - 1e-12
    return dict(rho=rho, p_perm=float((1 + cnt) / (n_perm + 1)), n=int(len(x)))


def spearman_cluster(cells, n_perm=10000, n_boot=2000, seed=0):
    """Cluster-aware Spearman on pooled seeds. cells: list over seeds of dict(x, y, u, z, sx, sy)
    (x, y = ln r of the two estimators, u = 4^3 block, z = ln N_FoF(CDM), sx/sy = substructure flags).
      rho                   pooled rank correlation
      p_block_perm          two-sided p: within each seed the 4^3 blocks are permuted, each block's x
                            values are paired with y values drawn (with replacement, to the block's size)
                            from the block it is mapped to -- keeps the spatial clustering of x and y
      rho_lo/hi (16-84)     hierarchical bootstrap: seeds, then blocks within seed
      rho_no_tie            pairs where not both ratios are exactly 1 (ln r = 0) removed
      rho_both_sub          only pairs where both estimators find substructure
      rho_partial_lnM       partial rank correlation at fixed ln N_FoF(CDM)"""
    rng = np.random.default_rng(seed)
    x = np.concatenate([c["x"] for c in cells]); y = np.concatenate([c["y"] for c in cells])
    z = np.concatenate([c["z"] for c in cells])
    sx = np.concatenate([c["sx"] for c in cells]); sy = np.concatenate([c["sy"] for c in cells])
    ok = np.isfinite(x) & np.isfinite(y)
    out = dict(n=int(ok.sum()), rho=_rho(x[ok], y[ok]))
    tie = (x == 0) & (y == 0)
    out["frac_both_tied"] = float(tie[ok].mean())
    k = ok & ~tie
    out["n_no_tie"] = int(k.sum()); out["rho_no_tie"] = _rho(x[k], y[k]) if k.sum() > 5 else None
    k = ok & sx & sy
    out["n_both_sub"] = int(k.sum()); out["rho_both_sub"] = _rho(x[k], y[k]) if k.sum() > 5 else None
    rxy = out["rho"]; rxz = _rho(x[ok], z[ok]); ryz = _rho(y[ok], z[ok])
    out["rho_x_lnM"], out["rho_y_lnM"] = rxz, ryz
    out["rho_partial_lnM"] = (rxy - rxz * ryz) / math.sqrt(max((1 - rxz ** 2) * (1 - ryz ** 2), 1e-300))
    # block permutation within seed
    blocks = []
    for c in cells:
        okc = np.isfinite(c["x"]) & np.isfinite(c["y"])
        xc, yc, uc = c["x"][okc], c["y"][okc], c["u"][okc]
        uu = np.unique(uc)
        blocks.append([(xc[uc == b], yc[uc == b]) for b in uu])
    xs_all = np.concatenate([bx for bl in blocks for bx, _ in bl])
    rx = _rank_fast(xs_all); rx = rx - rx.mean()
    cnt = 0
    for _ in range(n_perm):
        ys = []
        for bl in blocks:
            pi = rng.permutation(len(bl))
            for j, (bx, _) in enumerate(bl):
                src = bl[pi[j]][1]
                ys.append(src if len(src) == len(bx) else src[rng.integers(0, len(src), len(bx))])
        ry = _rank_fast(np.concatenate(ys)); ry = ry - ry.mean()
        den = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
        r = (rx * ry).sum() / den if den > 0 else 0.0
        cnt += abs(r) >= abs(out["rho"]) - 1e-12
    out["p_block_perm"] = float((1 + cnt) / (n_perm + 1)); out["n_block_perm"] = n_perm
    # hierarchical bootstrap of rho
    bs = []
    for _ in range(n_boot):
        xi, yi = [], []
        for si in rng.integers(0, len(blocks), len(blocks)):
            bl = blocks[si]
            for bj in rng.integers(0, len(bl), len(bl)):
                xi.append(bl[bj][0]); yi.append(bl[bj][1])
        xx, yy = np.concatenate(xi), np.concatenate(yi)
        bs.append(_rho(xx, yy))
    bs = np.asarray(bs); bs = bs[np.isfinite(bs)]
    out["rho_lo"], out["rho_hi"] = (float(v) for v in np.percentile(bs, [16, 84]))
    out["rho_lo95"], out["rho_hi95"] = (float(v) for v in np.percentile(bs, [2.5, 97.5]))
    out["frac_boot_rho_le_0"] = float((bs <= 0).mean())
    return out


# ----------------------------------------------------------------------------- main
def depth_thresholds(mhm):
    """native n_min = 20, depth R = 15 and 5 (T = M_hm/R), and a fixed 50-particle threshold."""
    out = {"native": 20.0, "nthr_50": 50.0}
    for R in (15.0, 5.0):
        t = mhm / R
        if t >= 20.0:
            out[f"depth_R{R:g}"] = t
    return out


NEW = ("sf_r200c_whole", "sf_r200c_cclip", "sf_r200c_in20")
SP_PAIRS = ("sf_full~ahf", "sf_r200c~ahf", "sf_full~sf_r200c", "sf_r200c_whole~ahf", "sf_r200c_cclip~ahf", "sf_r200c_in20~ahf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ahf", default=r"D:\cargo-target\tmp\ahf\npz")
    ap.add_argument("--root3d", default=r"C:\cosmo-runs\exp-3d")
    ap.add_argument("--out", default=r"D:\cargo-target\tmp\ahf\out")
    ap.add_argument("--out2", default=r"C:\cosmo-runs\analysis_v52\ahf_aperture")
    ap.add_argument("--n-perm-block", type=int, default=10000)
    a = ap.parse_args()
    os.makedirs(a.out2, exist_ok=True)
    cfg = d3.Cfg()
    groups, per, sp_cells, spc_in, gap, gap_sizes, pairs_dump = {}, {}, {}, {}, {}, {}, {}
    for seed, runs in sorted(X.runs_3d(a.root3d).items()):
        cname, cf, _ = [r for r in runs if r[2] == 0][0]
        C = io3.load(cf, cname)
        AC = X.AHF(os.path.join(a.ahf, cname + ".npz"))
        sat_c = d3.satellites_a1(C)
        sub_c, grp_c = C.maps()
        GC = d3.Grid(d3.read_positions(os.path.dirname(cf)), C.box)
        for wname, wf, mhm in sorted((r for r in runs if r[2] > 0), key=lambda r: r[2]):
            W = io3.load(wf, wname)
            AW = X.AHF(os.path.join(a.ahf, wname + ".npz"))
            sat_w = d3.satellites_a1(W)
            thr = depth_thresholds(mhm)
            tl = sorted(set(thr.values()))
            qc = X.group_quantities(AC, C, tl)
            qw = X.group_quantities(AW, W, tl)
            P = d3.prepare(C, W, cfg)
            iw, ic = P["iw"], P["ic"]
            k = d3.window_mask(W.h_nfof[iw], C.h_nfof[ic], mhm, cfg)
            aw, bc = iw[k], ic[k]
            ok = (qw["row"][aw] >= 0) & (qc["row"][bc] >= 0)
            aw, bc = aw[ok], bc[ok]
            ec, nc = aperture_masses(C, os.path.dirname(cf), bc)
            ew, nw = aperture_masses(W, os.path.dirname(wf), aw)
            sub_w, grp_w = W.maps()
            GW = d3.Grid(d3.read_positions(os.path.dirname(wf)), W.box)
            sc, detc = sphere_quantities(C, GC, sub_c, grp_c, bc, tl)
            sw, detw = sphere_quantities(W, GW, sub_w, grp_w, aw, tl)
            vc = ahf_variant_excl(AC, C, qc, bc, tl)
            vw = ahf_variant_excl(AW, W, qw, aw, tl)
            assert np.array_equal(sc["incl_R"][bc], nc[bc]) and np.array_equal(sc["cen_R"][bc], ec[bc])
            u = P["patch_c"][bc]
            lr, sub, fsub = {}, {}, {}
            with np.errstate(divide="ignore", invalid="ignore"):
                def put(key, xw, iw_, xc, ic_):
                    """xw/xc = (excl, incl) per group arrays"""
                    lr[key] = np.log(xw[0][aw] / xc[0][bc]) - np.log(xw[1][aw] / xc[1][bc])
                    sub[key] = (xw[1][aw] > xw[0][aw] + 1e-6) | (xc[1][bc] > xc[0][bc] + 1e-6)
                    fsub[key] = (1 - xc[0][bc] / xc[1][bc], 1 - xw[0][aw] / xw[1][aw])
                lr["sf_full"] = np.log(W.h_excl[aw] / C.h_excl[bc]) - np.log(W.h_incl[aw] / C.h_incl[bc])
                sub["sf_full"] = (W.h_incl[aw] > W.h_excl[aw] + 1e-6) | (C.h_incl[bc] > C.h_excl[bc] + 1e-6)
                fsub["sf_full"] = (1 - C.h_excl[bc] / C.h_incl[bc], 1 - W.h_excl[aw] / W.h_incl[aw])
                lr["sf_r200c"] = np.log(ew[aw] / ec[bc]) - np.log(nw[aw] / nc[bc])
                sub["sf_r200c"] = (nw[aw] > ew[aw]) | (nc[bc] > ec[bc])
                fsub["sf_r200c"] = (1 - ec[bc] / nc[bc], 1 - ew[aw] / nw[aw])
                lr["ahf"] = np.log(qw["excl_20"][aw] / qc["excl_20"][bc]) - np.log(qw["incl"][aw] / qc["incl"][bc])
                sub["ahf"] = (qw["incl"][aw] > qw["excl_20"][aw]) | (qc["incl"][bc] > qc["excl_20"][bc])
                fsub["ahf"] = (1 - qc["excl_20"][bc] / qc["incl"][bc], 1 - qw["excl_20"][aw] / qw["incl"][aw])
                for name, t in [("", 20.0)] + [("|" + n_, t_) for n_, t_ in thr.items()]:
                    T = f"{t:g}"
                    put("sf_r200c_whole" + name, (sw[f"whole_excl_{T}"], sw[f"whole_incl_{T}"]), aw, (sc[f"whole_excl_{T}"], sc[f"whole_incl_{T}"]), bc)
                    put("sf_r200c_cclip" + name, (sw[f"cclip_excl_{T}"], sw["incl_R"]), aw, (sc[f"cclip_excl_{T}"], sc["incl_R"]), bc)
                    put("sf_r200c_in20" + name, (sw[f"in_excl_{T}"], sw["incl_R"]), aw, (sc[f"in_excl_{T}"], sc["incl_R"]), bc)
                # fixed-depth variants (satellites / subhaloes below the threshold added back), excl_T / incl
                for name, t in thr.items():
                    ecT = es.excl_with_threshold(C.h_excl, sat_c[0], sat_c[1], np.full(len(C.h_nfof), t))
                    ewT = es.excl_with_threshold(W.h_excl, sat_w[0], sat_w[1], np.full(len(W.h_nfof), t))
                    lr[f"sf_full|{name}"] = np.log(ewT[aw] / ecT[bc]) - np.log(W.h_incl[aw] / C.h_incl[bc])
                    sub[f"sf_full|{name}"] = (W.h_incl[aw] > ewT[aw] + 1e-6) | (C.h_incl[bc] > ecT[bc] + 1e-6)
                    lr[f"ahf|{name}"] = np.log(qw[f"excl_{t:g}"][aw] / qc[f"excl_{t:g}"][bc]) - np.log(qw["incl"][aw] / qc["incl"][bc])
                    sub[f"ahf|{name}"] = (qw["incl"][aw] > qw[f"excl_{t:g}"][aw]) | (qc["incl"][bc] > qc[f"excl_{t:g}"][bc])
                    for v_ in AHF_VARIANTS:            # round 4
                        ew_, ec_ = vw[f"{v_}_{t:g}"], vc[f"{v_}_{t:g}"]
                        lr[f"{v_}|{name}"] = np.log(ew_[aw] / ec_[bc]) - np.log(qw["incl"][aw] / qc["incl"][bc])
                        sub[f"{v_}|{name}"] = (qw["incl"][aw] > ew_[aw]) | (qc["incl"][bc] > ec_[bc])
            # sanity: the in20 construction with every satellite counted reproduces sf_r200c (checked via T=20 >= clip)
            frac_c = np.nansum(nc[bc] - ec[bc]) / max(np.nansum(C.h_incl[bc] - C.h_excl[bc]), 1)
            frac_c_whole = np.nansum(sc["whole_incl_20"][bc] - sc["whole_excl_20"][bc]) / max(np.nansum(C.h_incl[bc] - C.h_excl[bc]), 1)
            g = groups.setdefault(f"{mhm:g}", {})
            for k_, v in lr.items():
                g.setdefault(k_, []).append((v, u, sub[k_]))
            cell = {}
            for pair in ("sf_full~ahf", "sf_r200c~ahf", "sf_full~sf_r200c"):
                a_, b_ = pair.split("~")
                cell[pair] = spearman_perm(lr[a_], lr[b_], seed=int(seed) * 7 + int(mhm))
            sp_cells.setdefault(f"{mhm:g}", {})[str(seed)] = cell
            lnM = np.log(C.h_nfof[bc])
            spc_in.setdefault(f"{mhm:g}", {})[str(seed)] = {k_: dict(lr=lr[k_], sub=sub[k_]) for k_ in ("sf_full", "sf_r200c", "ahf") + NEW}
            spc_in[f"{mhm:g}"][str(seed)]["_u"] = u; spc_in[f"{mhm:g}"][str(seed)]["_z"] = lnM
            # finder-gap accounting, CDM and WDM members separately
            tc, szc = gap_accounting(AC, qc, C, sub_c, detc, bc)
            tw, szw = gap_accounting(AW, qw, W, sub_w, detw, aw)
            gm = gap.setdefault(f"{mhm:g}", dict(cdm={}, wdm={}))
            for side, t_ in (("cdm", tc), ("wdm", tw)):
                for kk, vv in t_.items():
                    gm[side][kk] = gm[side].get(kk, 0) + vv
            gs = gap_sizes.setdefault(f"{mhm:g}", dict(cdm={}, wdm={}))
            for side, s_ in (("cdm", szc), ("wdm", szw)):
                for kk, vv in s_.items():
                    gs[side].setdefault(kk, []).extend(vv)
            dump = pairs_dump.setdefault(f"{mhm:g}", {})
            for k_ in ("sf_full", "sf_r200c", "ahf") + NEW:
                dump.setdefault(f"lr_{k_}", []).append(lr[k_]); dump.setdefault(f"sub_{k_}", []).append(sub[k_])
                dump.setdefault(f"fC_{k_}", []).append(fsub[k_][0]); dump.setdefault(f"fW_{k_}", []).append(fsub[k_][1])
            dump.setdefault("seed", []).append(np.full(len(bc), seed)); dump.setdefault("u", []).append(u)
            dump.setdefault("lnM_cdm", []).append(lnM)
            per.setdefault(str(seed), {})[f"{mhm:g}"] = dict(n=int(len(aw)), frac_cdm_sat_mass_inside_r200c=float(frac_c),
                                                            frac_cdm_sat_mass_subtracted_by_whole=float(frac_c_whole),
                                                            thresholds={n_: float(t) for n_, t in thr.items()})
            print(f"seed {seed} M_hm {mhm:g}: n={len(aw)}  inside r200c: {frac_c:.2f} (whole {frac_c_whole:.2f})  "
                  f"p_sub clip/whole/ahf {sub['sf_r200c'].mean():.2f}/{sub['sf_r200c_whole'].mean():.2f}/{sub['ahf'].mean():.2f}", flush=True)

    res, lines = {}, ["Excl/incl double ratio WDM/CDM, seed-combined: median of pooled ln r; 16-84% from the HIERARCHICAL bootstrap",
                      "(seeds, then 4^3 spatial blocks within seed; estimators.combined_median, the estimator of Table 6). Mean = exp<ln r>.",
                      "Bootstrap draws are keyed on the sample (estimators.KEYED), so every interval is reproducible.",
                      "sf_r200c = v5.2 particle-clipped; sf_r200c_whole / _cclip / _in20 = round-3 whole-subhalo estimators (see the script).", ""]
    sp_out = {}
    for m in sorted(groups, key=float):
        res[m] = {}
        lines.append(f"M_hm = {m}")
        for k_ in groups[m]:
            res[m][k_] = es.combined_median(groups[m][k_], None, cfg.n_boot)
        for k_ in groups[m]:
            if "|" not in k_:
                d = res[m][k_]
                lines.append(f"  {k_:15s} median {d['ratio']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}]  mean {d['gmean']:.4f} [{d['gmean_lo']:.4f}, {d['gmean_hi']:.4f}]"
                             f"  n={d['n']}  p_sub={d['p_sub']:.3f} [{d['p_sub_lo']:.3f}, {d['p_sub_hi']:.3f}]"
                             f"  cond<ln r>={d['cond_mean_ln']:.4f} [{d['cond_mean_ln_lo']:.4f}, {d['cond_mean_ln_hi']:.4f}]  frac_tie={d['frac_tie']:.3f}")
        lines.append("  fixed depth (excl_T / incl; T = M_hm/R):")
        for k_ in groups[m]:
            if "|" in k_:
                d = res[m][k_]
                lines.append(f"    {k_:30s} median {d['ratio']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}]  mean {d['gmean']:.4f} [{d['gmean_lo']:.4f}, {d['gmean_hi']:.4f}]  p_sub={d['p_sub']:.3f}")
        pooled_sp = {}
        for pair in ("sf_full~ahf", "sf_r200c~ahf", "sf_full~sf_r200c"):
            a_, b_ = pair.split("~")
            xs = [v[0] for v in groups[m][a_]]
            ys = [v[0] for v in groups[m][b_]]
            pooled_sp[pair] = spearman_perm_strat(xs, ys, seed=int(m))
        res[m]["spearman_pooled"] = pooled_sp
        # cluster-aware Spearman (round 3)
        sp_out[m] = {}
        for pair in SP_PAIRS:
            a_, b_ = pair.split("~")
            cells = [dict(x=c[a_]["lr"], y=c[b_]["lr"], u=c["_u"], z=c["_z"], sx=c[a_]["sub"], sy=c[b_]["sub"]) for _, c in sorted(spc_in[m].items())]
            d = spearman_cluster(cells, n_perm=a.n_perm_block, seed=int(m) + 11)
            d["p_perm_within_seed_pairs"] = (pooled_sp[pair]["p_perm"] if pair in pooled_sp else
                                             spearman_perm_strat([c["x"] for c in cells], [c["y"] for c in cells], seed=int(m))["p_perm"])
            percell = []
            for s_, c in sorted(spc_in[m].items()):
                dc = spearman_cluster([dict(x=c[a_]["lr"], y=c[b_]["lr"], u=c["_u"], z=c["_z"], sx=c[a_]["sub"], sy=c[b_]["sub"])],
                                      n_perm=2000, n_boot=200, seed=int(s_) * 7 + int(float(m)))
                percell.append(dict(seed=int(s_), rho=dc["rho"], p_block_perm=dc["p_block_perm"], rho_no_tie=dc["rho_no_tie"], n=dc["n"]))
            d["per_seed"] = percell
            sp_out[m][pair] = d
            lines.append(f"  Spearman {pair:20s} rho {d['rho']:.3f} [{d['rho_lo']:.3f}, {d['rho_hi']:.3f}] p_block {d['p_block_perm']:.2g} p_pairperm {d['p_perm_within_seed_pairs']:.2g}"
                         f" | no-tie rho {d['rho_no_tie']:.3f} (n={d['n_no_tie']}, tied {d['frac_both_tied']:.2f})"
                         f" | both-sub rho {(d['rho_both_sub'] if d['rho_both_sub'] is not None else float('nan')):.3f} (n={d['n_both_sub']})"
                         f" | partial|lnM {d['rho_partial_lnM']:.3f} | cells p_block<0.05 {sum(c['p_block_perm'] < 0.05 for c in percell)}/{len(percell)}")
        res[m]["spearman_cluster"] = sp_out[m]
        lines.append("")
    open(os.path.join(a.out, "aperture_check.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(X.jsonable(dict(pooled=res, per_seed=per, spearman_cells=sp_cells,
                              note="pooled: hierarchical bootstrap (combined_median, keyed draws); spearman_pooled: within-seed pair "
                                   "permutation (20000 draws, floor p = 5e-5); spearman_cluster: round-3 cluster-aware statistics "
                                   "(within-seed 4^3-block permutation, hierarchical-bootstrap rho intervals, tie-free, both-sub, partial)")),
              open(os.path.join(a.out, "aperture_check.json"), "w"), indent=1)
    # finder-gap diagnostics
    gap_out = {}
    for m in sorted(gap, key=float):
        gap_out[m] = {}
        for side in ("cdm", "wdm"):
            t_, s_ = gap[m][side], gap_sizes[m][side]
            d = dict(totals=t_)
            d["frac_ahf_sub_also_sf"] = t_["both"] / max(t_["ahf_sub"], 1)
            d["frac_sf_sub_also_ahf"] = t_["both"] / max(t_["sf_sub"], 1)
            d["ahf_sub_over_sf_sub"] = t_["ahf_sub"] / max(t_["sf_sub"], 1)
            d["ahf_sub_frac_of_incl"] = t_["ahf_sub"] / max(t_["ahf_incl"], 1)
            d["sf_sub_frac_of_incl"] = t_["sf_sub"] / max(t_["sf_incl_R"], 1)
            d["mean_subs_per_group_with_sub"] = dict(ahf=t_["n_ahf_subs"] / max(t_["n_groups_ahf_sub"], 1), sf=t_["n_sf_subs"] / max(t_["n_groups_sf_sub"], 1))
            an, sn = np.asarray(s_.get("ahf_npart", []), float), np.asarray(s_.get("sf_s_n", []), float)
            d["ahf_sub_npart_pct"] = np.percentile(an, [16, 50, 84]).tolist() if an.size else None
            d["sf_sub_s_n_pct"] = np.percentile(sn, [16, 50, 84]).tolist() if sn.size else None
            mt = s_.get("ahf_match", [])
            kinds = {}
            for npa, ssn, kind, mf, ih in mt:
                kinds.setdefault(kind, []).append((npa, ssn, mf, ih))
            d["ahf_sub_owner"] = {kk: dict(n=len(v), npart_sum=float(sum(x[0] for x in v)),
                                           median_ahf_over_sf_mass=(float(np.median([x[0] / x[1] for x in v if x[1] == x[1] and x[1] > 0])) if kk != "unbound" else None),
                                           median_majority_frac=float(np.median([x[2] for x in v])),
                                           inhost_sum=float(sum(x[3] for x in v)),
                                           inhost_dedup=float(t_.get("ahf_sub_inhost_" + kk, 0)),
                                           inhost_dedup_frac_of_ahf_sub=float(t_.get("ahf_sub_inhost_" + kk, 0)) / max(t_["ahf_sub"], 1),
                                           npart_sum_frac_of_all_npart=float(sum(x[0] for x in v)) / max(sum(x[0] for x in mt), 1))
                                  for kk, v in kinds.items()}
            gap_out[m][side] = d
    # conditional-shift decomposition on the pooled pairs
    dec = {}
    for m, dmp in pairs_dump.items():
        D = {k_: np.concatenate(v) for k_, v in dmp.items()}
        np.savez_compressed(os.path.join(a.out2, f"pairs_{m}.npz"), **D)
        dd = {}
        for k_ in ("sf_full", "sf_r200c", "ahf") + NEW:
            s = D[f"sub_{k_}"].astype(bool)
            fC, fW, l = D[f"fC_{k_}"], D[f"fW_{k_}"], D[f"lr_{k_}"]
            subC = fC > 1e-9; subW = fW > 1e-9
            dd[k_] = dict(p_sub=float(s.mean()), mean_ln=float(l.mean()), cond_mean_ln=float(l[s].mean()),
                          p_sub_cdm=float(subC.mean()), p_sub_wdm=float(subW.mean()),
                          mean_neg_ln1mf_cdm=float(-np.log1p(-fC).mean()), mean_neg_ln1mf_wdm=float(-np.log1p(-fW).mean()),
                          cond_fC_given_subC=float(fC[subC].mean()) if subC.any() else None,
                          cond_fC_median_given_subC=float(np.median(fC[subC])) if subC.any() else None,
                          cond_fW_given_subW=float(fW[subW].mean()) if subW.any() else None)
        a_, b_ = D["sub_ahf"].astype(bool), D["sub_sf_r200c_cclip"].astype(bool)
        c_ = D["sub_sf_r200c"].astype(bool)
        for name, ref in (("cclip", b_), ("clip", c_)):
            dd[f"ahf_vs_{name}_overlap"] = dict(
                n_both=int((a_ & ref).sum()), n_ahf_only=int((a_ & ~ref).sum()), n_sf_only=int((~a_ & ref).sum()),
                ahf_mean_ln_both=float(D["lr_ahf"][a_ & ref].mean()) if (a_ & ref).any() else None,
                sf_mean_ln_both=float(D[f"lr_sf_r200c{'_cclip' if name == 'cclip' else ''}"][a_ & ref].mean()) if (a_ & ref).any() else None,
                sf_mean_ln_sf_only=float(D[f"lr_sf_r200c{'_cclip' if name == 'cclip' else ''}"][~a_ & ref].mean()) if (~a_ & ref).any() else None,
                ahf_mean_ln_ahf_only=float(D["lr_ahf"][a_ & ~ref].mean()) if (a_ & ~ref).any() else None,
                sf_sum_ln_sf_only_over_sf_sum_ln=float(D[f"lr_sf_r200c{'_cclip' if name == 'cclip' else ''}"][~a_ & ref].sum() /
                                                      D[f"lr_sf_r200c{'_cclip' if name == 'cclip' else ''}"].sum()))
        dec[m] = dd
    json.dump(X.jsonable(dict(gap=gap_out, decomposition=dec, per_seed=per)), open(os.path.join(a.out2, "finder_gap.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

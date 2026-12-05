#!/usr/bin/env python
r"""256^3/L20 extra seeds (paper v5.2): per-pair analyses of one CDM/WDM pair, saved as compact npz/json.

Reads a subfind3d finder directory and the directory holding snap_a1.0000.bin for each run (read-only).

  pair    : (a) v51lib.d3 field double ratios + depth_tests (add-back)
            (c) common-aperture profile, R = f r200m(CDM partner), f = 0.5, 1, 1.5, 2, plus whole FoF
                (estimators of expert_tests/t1_aperture_profile.py)
            (e) per-halo arrays of the matched central (FoF-window) pairs, with the 128^3 partner of the same
                seed matched by position, and that 128^3 pair's excl/FoF double ratio
  sats    : (d) ID-matched satellite retained fraction (Table 7 pairs of d3.sub_same_objects), with bound and
                Jacobi-radius masses (expert_tests/t3_sat_jacobi_ahf.py, without AHF)
  nmin    : (b) native n_min rerun pair analysis via native_nmin3d.analyse (finder run by the driver)
  pooled  : pooled results over seeds -> n256_seeds_v52.json (+ text lines)

Used by pipeline_n256_seeds.py; `python n256_seeds.py smoke` checks seed 42 against the paper.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "v51"))
sys.path.insert(0, os.path.join(HERE, "..", "v3d"))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from v51lib import d3, estimators as es  # noqa: E402
from v3dlib import io as io3  # noqa: E402

R3 = r"C:\cosmo-runs\exp-3d"
OUT = r"C:\cosmo-runs\analysis_v52\n256_seeds"
FS = (0.5, 1.0, 1.5, 2.0)
DLNA_SNAP = math.log(10) / 31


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
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def mind(d, box):
    return (d + box / 2) % box - box / 2


# ----------------------------------------------------------------------------- (c) aperture, as t1
def member(M, G, sub_of, grp_of, g, R):
    c = M.h_pos[g]
    idx, _, _ = G.around(c, R)
    so, go = sub_of[idx], grp_of[idx]
    mine = (go == g) & (so >= 0)
    cs = int(M.h_central[g])
    incl = float(mine.sum()); cen = float((so == cs).sum())
    sats = np.where((M.s_gid == g) & ~M.s_cen)[0]
    if len(sats):
        dv = mind(M.s_pos[sats] - c, M.box)
        cin = np.sqrt((dv ** 2).sum(1)) < R
        sel = sats[cin]
        n_in = np.array([(so == s).sum() for s in sel], float)
        incl_w = incl + float((M.s_n[sel] - n_in).sum())
        excl_w = incl - float(n_in.sum())
    else:
        incl_w, excl_w = incl, incl
    return cen, incl, excl_w, incl_w


# ----------------------------------------------------------------------------- (e) 128^3 partner
def match_128(C, bc, C1, P1, cfg):
    """For each 256^3 CDM window halo bc: the 128^3 CDM group of the same seed at the same position (nearest centre
    within 0.5 r200m(256) and FoF mass within x3 in physical units), its WDM partner, and that pair's ln excl/FoF."""
    f = (C.n_side / C1.n_side) ** 3 * (C1.box / C.box) ** 3     # 256 particles per 128 particle (8 at equal box)
    w_of_c = np.full(len(C1.h_nfof), -1, np.int64)
    w_of_c[P1["ic"]] = P1["iw"]
    W1 = P1["W"]
    n = len(bc)
    g1 = np.full(n, -1, np.int64); w1 = np.full(n, -1, np.int64); dist = np.full(n, np.nan)
    lr1 = np.full(n, np.nan); win1 = np.zeros(n, bool)
    fof1c = np.full(n, np.nan); fof1w = np.full(n, np.nan)
    for i, b in enumerate(bc):
        d = np.sqrt((mind(C1.h_pos - C.h_pos[b], C.box) ** 2).sum(1))
        mr = C1.h_nfof * f / C.h_nfof[b]
        k = np.where((d < 0.5 * C.h_r200m[b]) & (mr > 1 / 3) & (mr < 3))[0]
        if not len(k):
            continue
        j = int(k[np.argmin(d[k])])
        g1[i], dist[i], fof1c[i] = j, d[j], C1.h_nfof[j]
        wj = int(w_of_c[j])
        if wj >= 0:
            w1[i] = wj; fof1w[i] = W1.h_nfof[wj]
            lr1[i] = np.log(W1.h_excl[wj] / C1.h_excl[j]) - np.log(W1.h_nfof[wj] / C1.h_nfof[j])
            win1[i] = bool(d3.window_mask(np.array([W1.h_nfof[wj]]), np.array([C1.h_nfof[j]]), W1.mhm, cfg)[0])
    return dict(p128_cdm_gid=g1, p128_wdm_gid=w1, p128_dist=dist, p128_lr_excl_over_fof=lr1, p128_in_window=win1,
                p128_fof_cdm=fof1c, p128_fof_wdm=fof1w)


def analyse_pair(cf, csnap, wf, wsnap, label, out_dir, r128=None):
    """(a) + (c) + (e) for one CDM/WDM pair. r128 = (cdm128_finder, wdm128_finder) of the same seed or None."""
    cfg = d3.Cfg()
    C = io3.load(cf, "cdm"); W = io3.load(wf, "wdm")
    P = d3.prepare(C, W, cfg)
    fdr = d3.field_double_ratios(P, cfg, label)
    dep = d3.depth_tests(P, cfg, label)
    iw, ic = P["iw"], P["ic"]
    k = d3.window_mask(W.h_nfof[iw], C.h_nfof[ic], W.mhm, cfg)
    aw, bc = iw[k], ic[k]
    arr = {}
    for q, v in fdr["_obj"].items():
        arr["fdr_" + q] = np.asarray(v)
    for name, d in dep.items():
        if isinstance(d, dict) and "_lr" in d:
            arr[f"dep_{name}_lr"] = d["_lr"]; arr[f"dep_{name}_units"] = d["_units"]; arr[f"dep_{name}_sub"] = d["_sub"]
            arr[f"dep_{name}_thr"] = np.array(d["spec"]["thr"] if d["spec"]["kind"] == "particles" else -1.0)
    # (c) aperture profile
    sc, gc = C.maps(); sw, gw = W.maps()
    GC = d3.Grid(d3.read_positions(csnap), C.box)
    GW = d3.Grid(d3.read_positions(wsnap), W.box)
    with np.errstate(divide="ignore", invalid="ignore"):
        arr["ap_whole"] = np.log(W.h_excl[aw] / W.h_incl[aw]) - np.log(C.h_excl[bc] / C.h_incl[bc])
        for f in FS:
            lc, lw = [], []
            for a_, b_ in zip(aw, bc):
                R = f * C.h_r200m[b_]
                c1 = member(C, GC, sc, gc, b_, R); w1 = member(W, GW, sw, gw, a_, R)
                lc.append(np.log(w1[0] / w1[1]) - np.log(c1[0] / c1[1]))
                lw.append(np.log(w1[2] / w1[3]) - np.log(c1[2] / c1[3]))
            arr[f"ap_clip_{f:g}"] = np.array(lc); arr[f"ap_wsat_{f:g}"] = np.array(lw)
    del GC, GW, sc, gc, sw, gw
    # (e) per-halo arrays
    H = dict(w_gid=aw, c_gid=bc, units=P["patch_c"][bc], c_pos=C.h_pos[bc], w_pos=W.h_pos[aw])
    for q, at in (("fof", "h_nfof"), ("excl", "h_excl"), ("incl", "h_incl"), ("m200c", "h_m200c"), ("m200m", "h_m200m"),
                  ("r200c", "h_r200c"), ("r200m", "h_r200m")):
        H["c_" + q] = getattr(C, at)[bc]; H["w_" + q] = getattr(W, at)[aw]
    H["mp"] = np.array(C.mp); H["box"] = np.array(C.box); H["mhm"] = np.array(W.mhm)
    with np.errstate(divide="ignore", invalid="ignore"):
        H["lr_excl_over_fof"] = np.log(W.h_excl[aw] / C.h_excl[bc]) - np.log(W.h_nfof[aw] / C.h_nfof[bc])
    for kk in [k_ for k_ in arr if k_.startswith("ap_")]:
        H["lr_" + kk] = arr[kk]
    if r128 is not None:
        C1 = io3.load(r128[0], "cdm128"); W1 = io3.load(r128[1], "wdm128")
        P1 = d3.prepare(C1, W1, cfg)
        H.update(match_128(C, bc, C1, P1, cfg))
    np.savez_compressed(os.path.join(out_dir, f"pair_{label}.npz"), **arr)
    np.savez_compressed(os.path.join(out_dir, f"halos_{label}.npz"), **H)
    summ = dict(label=label, mhm_own=float(W.mhm), mp=float(C.mp), n_pairs=int(len(aw)),
                field=jsonable({kk: v for kk, v in fdr.items()}), depth=jsonable(dep),
                aperture={kk: dict(n=int(np.isfinite(v).sum()), median=float(np.exp(np.nanmedian(v))), mean=float(np.exp(np.nanmean(v))))
                          for kk, v in arr.items() if kk.startswith("ap_") and np.isfinite(v).any()})
    if r128 is not None:
        m = np.isfinite(H["p128_lr_excl_over_fof"]) & np.isfinite(H["lr_excl_over_fof"])
        summ["p128"] = dict(n_matched=int((H["p128_cdm_gid"] >= 0).sum()), n_with_pair=int(m.sum()),
                            n_in_128_window=int(H["p128_in_window"].sum()),
                            gmean_256_same=float(np.exp(H["lr_excl_over_fof"][m].mean())) if m.any() else None,
                            gmean_128_same=float(np.exp(H["p128_lr_excl_over_fof"][m].mean())) if m.any() else None)
    json.dump(summ, open(os.path.join(out_dir, f"pair_{label}.json"), "w"), indent=1)
    return summ


# ----------------------------------------------------------------------------- (d) satellites, as t3 (no AHF)
def _jacobi(M, G, b, last):
    if not (M.b_surv[b] and M.b_end_snap[b] == last):
        return None
    s = int(M.b_end_sid[b])
    if M.s_cen[s] or M.s_gid[s] < 0:
        return None
    g = int(M.s_gid[s]); hc = M.h_pos[g]; sc = M.s_pos[s]
    d = float(np.sqrt((mind(sc - hc, M.box) ** 2).sum()))
    cnt = lambda c, R: len(G.around(c, R)[0])
    Mh = cnt(hc, d)
    out = dict(bound=float(M.s_n[s]))
    for bg in (False, True):
        m = float(M.s_n[s])
        for _ in range(20):
            rJ = d * (max(m, 1.0) / (3.0 * max(Mh, 1))) ** (1 / 3)
            mm = float(cnt(sc, rJ))
            if bg:
                lo, hi = max(d - rJ, 0.0), d + rJ
                shell = cnt(hc, hi) - cnt(hc, lo)
                mm -= shell / (4 / 3 * np.pi * (hi ** 3 - lo ** 3)) * 4 / 3 * np.pi * rJ ** 3
            mm = max(mm, 1.0)
            if abs(mm - m) < 0.5:
                m = mm; break
            m = mm
        out["rJbg" if bg else "rJ"] = m
    return out


def analyse_sats(cf, csnap, wf, wsnap, label, out_dir):
    cfg = d3.Cfg()
    C = io3.load(cf, "cdm"); W = io3.load(wf, "wdm")
    o = d3.sub_same_objects(C, W, cfg, label)
    if "_obj" not in o:
        json.dump(jsonable(o), open(os.path.join(out_dir, f"sats_{label}.json"), "w"), indent=1)
        return o
    ob = o["_obj"]
    wa, cb = ob["w_branch"], ob["c_branch"]
    n = len(wa)
    A = dict(w_branch=wa, c_branch=cb, units=ob["units"], ids=ob["ids"], aw=W.b_ainf[wa], ac=C.b_ainf[cb],
             excl_pre_w=W.b_excl_pre[wa], excl_pre_c=C.b_excl_pre[cb], nlast_w=W.b_nlast[wa], nlast_c=C.b_nlast[cb],
             lr_ret=ob["excl_a1_over_excl_pre"])
    for side, M, br, snap in (("c", C, cb, csnap), ("w", W, wa, wsnap)):
        G = d3.Grid(d3.read_positions(snap), M.box)
        last = M.b_end_snap.max()
        for kk in ("bound", "rJ", "rJbg"):
            A[f"{kk}_{side}"] = np.full(n, np.nan)
        for i, b in enumerate(br):
            r = _jacobi(M, G, int(b), last)
            if r:
                for kk, v in r.items():
                    A[f"{kk}_{side}"][i] = v
        del G
    np.savez_compressed(os.path.join(out_dir, f"sats_{label}.npz"), **A)
    s = sat_summary([A], [0])
    s.update(label=label, n_pairs_window=int(o["n"]), table7_retained=jsonable(o["excl_a1_over_excl_pre"]),
             table7_retained_ids_only=jsonable(o["excl_a1_over_excl_pre_ids_only"]))
    json.dump(s, open(os.path.join(out_dir, f"sats_{label}.json"), "w"), indent=1)
    return s


def sat_summary(arrs, seeds, nb=2000):
    """t3-style: medians of per-pair ln retained-fraction double ratios, both branches surviving as satellites;
    16-84% bootstrap over seeds then pairs. Strata: ID-matched, ID & synchronous infall, all."""
    rng = np.random.default_rng(2)
    cat = {k: np.concatenate([a[k] for a in arrs]) for k in arrs[0]}
    sd = np.concatenate([np.full(len(a["w_branch"]), s) for a, s in zip(arrs, seeds)])
    ids = cat["ids"].astype(bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        sync = np.abs(np.log(cat["aw"] / cat["ac"])) <= 1.01 * DLNA_SNAP
    res = {}
    for lab, extra in (("ID", ids), ("ID_sync", ids & sync), ("all", np.ones(len(sd), bool))):
        base = extra & np.isfinite(cat["bound_w"]) & np.isfinite(cat["bound_c"])
        line = dict(n_surviving_both=int(base.sum()))
        for est in ("bound", "rJ", "rJbg"):
            k = base & np.isfinite(cat[f"{est}_w"]) & np.isfinite(cat[f"{est}_c"])
            if k.sum() < 8:
                line[est] = dict(n=int(k.sum())); continue
            lr = np.log(cat[f"{est}_w"][k] / cat["excl_pre_w"][k]) - np.log(cat[f"{est}_c"][k] / cat["excl_pre_c"][k])
            s_ = sd[k]; us = np.unique(s_); b = []
            for _ in range(nb):
                ss = rng.choice(us, len(us))
                b.append(np.median(np.concatenate([rng.choice(lr[s_ == q], (s_ == q).sum()) for q in ss])))
            line[est] = dict(n=int(k.sum()), median=float(np.exp(np.median(lr))), ci=np.exp(np.percentile(b, [16, 84])).tolist(),
                             mean=float(np.exp(lr.mean())))
        res[lab] = line
    return res


def table7_pooled(arrs, seeds, ids_only=True):
    """Table 7 estimator (combined_median, one group per seed, host units) of the retained fraction."""
    g = []
    for a in arrs:
        k = np.isfinite(a["lr_ret"]) & (a["aw"] > 0) & (a["ac"] > 0)
        if ids_only:
            k &= a["ids"].astype(bool)
        g.append((a["lr_ret"][k], a["units"][k], None))
    r = es.combined_median(g, None, 2000)
    return {k: r.get(k) for k in ("n", "ratio", "lo", "hi", "gmean", "gmean_lo", "gmean_hi")}


# ----------------------------------------------------------------------------- (b) native n_min
def analyse_nmin(cf, wf, nmin, label, out_dir):
    import native_nmin3d as nn
    arr, meta = nn.analyse(cf, wf, "cdm", "wdm", nmin, label)
    np.savez_compressed(os.path.join(out_dir, f"nmin_{label}.npz"), **arr)
    json.dump(jsonable(meta), open(os.path.join(out_dir, f"nmin_{label}.json"), "w"), indent=1)
    return meta


# ----------------------------------------------------------------------------- smoke check
def smoke(out_dir):
    """Seed 42 (existing production 256^3/L20 pair): must give 25 pairs, excl/FoF mean ~1.088, aperture whole 1.0817."""
    d = os.path.join(out_dir, "smoke_s42"); os.makedirs(d, exist_ok=True)
    c, w = os.path.join(R3, "cdm_n256_v5"), os.path.join(R3, "wdm3000_n256_v5")
    s = analyse_pair(os.path.join(c, "finder"), c, os.path.join(w, "finder"), w, "wdm3000_s42", d,
                     r128=(os.path.join(R3, "cdm_s42", "finder"), os.path.join(R3, "wdm3000_s42", "finder")))
    e = s["field"]["excl_over_fof"]
    print(f"smoke s42: pairs {s['n_pairs']}  excl/FoF median {e['ratio']:.4f} mean {e['gmean']:.4f}  "
          f"aperture whole mean {s['aperture']['ap_whole']['mean']:.4f}  p128 {s.get('p128')}", flush=True)
    ok = s["n_pairs"] == 25 and abs(e["gmean"] - 1.0885) < 0.002 and abs(s["aperture"]["ap_whole"]["mean"] - 1.0817) < 0.002
    print("SMOKE_OK" if ok else "SMOKE_FAIL", flush=True)
    return ok


if __name__ == "__main__":
    if sys.argv[1:2] == ["smoke"]:
        os.makedirs(OUT, exist_ok=True)
        sys.exit(0 if smoke(OUT) else 1)

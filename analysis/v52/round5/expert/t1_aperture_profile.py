# Round 5h copy of t1_aperture_profile.py (expert_tests); output redirected to COSMO_RUNS/analysis_v52/round5/expert_tests.
"""Test 1 (read-only): excl/incl WDM/CDM double ratio inside a common physical aperture R = f * r200m(CDM partner),
applied about each member's own group centre, f = 0.5, 1, 1.5, 2, plus the whole FoF group.
Two in-sphere estimators (as aperture_check.py):
  clip : incl = group-bound particles in sphere, excl = central-subhalo particles in sphere
  whole: satellites centred in the sphere are subtracted whole (their outside parts added to incl)
128^3 five seeds at M_hm 3000 and 1000; 256^3/L20 seed 42 (M_hm 24000 own particles).
Intervals: object bootstrap (128^3: seeds resampled, then pairs), 16-84%. Writes only to the scratchpad."""
import os, sys, json
import numpy as np
AN = r"C:\Users\ricej\OneDrive\Documents\RustGames\gpu-cosmology-testbed\analysis"
sys.path[:0] = [os.path.join(AN, "ahf"), os.path.join(AN, "v51"), os.path.join(AN, "v3d")]
from v51lib import d3
from v3dlib import io as io3
R3 = r"C:\cosmo-runs\exp-3d"
FS = (0.5, 1.0, 1.5, 2.0)
cfg = d3.Cfg()


def member(M, G, sub_of, grp_of, g, R):
    c = M.h_pos[g]
    idx, _, _ = G.around(c, R)
    so, go = sub_of[idx], grp_of[idx]
    mine = (go == g) & (so >= 0)
    cs = int(M.h_central[g])
    incl = float(mine.sum()); cen = float((so == cs).sum())
    sats = np.where((M.s_gid == g) & ~M.s_cen)[0]
    if len(sats):
        dv = (M.s_pos[sats] - c + M.box / 2) % M.box - M.box / 2
        cin = np.sqrt((dv ** 2).sum(1)) < R
        sel = sats[cin]
        n_in = np.array([(so == s).sum() for s in sel], float)
        incl_w = incl + float((M.s_n[sel] - n_in).sum())
        excl_w = incl - float(n_in.sum())
    else:
        incl_w, excl_w = incl, incl
    return cen, incl, excl_w, incl_w


def run_pair(cdir, cname, wdir, wname):
    C = io3.load(os.path.join(cdir, "finder"), cname); W = io3.load(os.path.join(wdir, "finder"), wname)
    P = d3.prepare(C, W, cfg)
    iw, ic = P["iw"], P["ic"]
    k = d3.window_mask(W.h_nfof[iw], C.h_nfof[ic], W.mhm, cfg)
    aw, bc = iw[k], ic[k]
    out = {"whole": np.log(W.h_excl[aw] / W.h_incl[aw]) - np.log(C.h_excl[bc] / C.h_incl[bc])}
    sc, gc = C.maps(); sw, gw = W.maps()
    GC = d3.Grid(d3.read_positions(cdir), C.box)
    GW = d3.Grid(d3.read_positions(wdir), W.box)
    for f in FS:
        lc, lw = [], []
        for a_, b_ in zip(aw, bc):
            R = f * C.h_r200m[b_]
            c1 = member(C, GC, sc, gc, b_, R); w1 = member(W, GW, sw, gw, a_, R)
            lc.append(np.log(w1[0] / w1[1]) - np.log(c1[0] / c1[1]))
            lw.append(np.log(w1[2] / w1[3]) - np.log(c1[2] / c1[3]))
        out[f"clip_{f}"] = np.array(lc); out[f"wsat_{f}"] = np.array(lw)
    # radius check: r200m/r200c of CDM partners
    out["r200m_over_r200c"] = C.h_r200m[bc] / C.h_r200c[bc]
    return out


def boot(lr, seed, n=2000, rng=np.random.default_rng(1)):
    us = np.unique(seed); med, mn = [], []
    for _ in range(n):
        ss = rng.choice(us, len(us))
        x = np.concatenate([rng.choice(lr[seed == s], (seed == s).sum()) for s in ss])
        med.append(np.median(x)); mn.append(np.mean(x))
    q = lambda v: np.exp(np.percentile(v, [16, 84]))
    return q(med), q(mn)


res = {}
cases = [("128_3000", [(f"cdm_s{s}", f"wdm3000_s{s}", s) for s in range(42, 47)]),
         ("128_1000", [(f"cdm_s{s}", f"wdm1000_s{s}", s) for s in range(42, 47)]),
         ("256L20_s42", [("cdm_n256_v5", "wdm3000_n256_v5", 42)])]
for tag, lst in cases:
    acc = {}
    seeds = []
    for cn, wn, s in lst:
        o = run_pair(os.path.join(R3, cn), cn, os.path.join(R3, wn), wn)
        for kk, v in o.items():
            acc.setdefault(kk, []).append(v)
        seeds.append(np.full(len(o["whole"]), s))
        print(tag, cn, len(o["whole"]), "pairs", flush=True)
    seed = np.concatenate(seeds)
    acc = {kk: np.concatenate(v) for kk, v in acc.items()}
    tot = acc["whole"].mean()
    row = {"n": int(len(seed)), "r200m_over_r200c_med": float(np.median(acc["r200m_over_r200c"]))}
    print(f"\n{tag}: n={len(seed)}, median r200m/r200c(CDM) = {row['r200m_over_r200c_med']:.2f}")
    print("  estimator      median [16,84]           mean exp<ln r> [16,84]     share of whole-group <ln r>")
    for kk in ["clip_0.5", "wsat_0.5", "clip_1.0", "wsat_1.0", "clip_1.5", "wsat_1.5", "clip_2.0", "wsat_2.0", "whole"]:
        x = acc[kk]; ok = np.isfinite(x); x = x[ok]; sd = seed[ok]
        qm, qa = boot(x, sd) if len(np.unique(sd)) > 1 else boot(x, np.arange(len(x)))
        row[kk] = dict(median=float(np.exp(np.median(x))), med_ci=qm.tolist(), mean=float(np.exp(x.mean())), mean_ci=qa.tolist(),
                       share=float(x.mean() / tot), n=int(ok.sum()))
        print(f"  {kk:10s}  {np.exp(np.median(x)):.4f} [{qm[0]:.4f},{qm[1]:.4f}]   {np.exp(x.mean()):.4f} [{qa[0]:.4f},{qa[1]:.4f}]   {x.mean()/tot:.2f}")
    res[tag] = row
OUTD = os.path.join(os.environ.get("COSMO_RUNS", r"C:\cosmo-runs"), "analysis_v52", "round5", "expert_tests")
json.dump(res, open(os.path.join(OUTD, "t1_aperture_profile.json"), "w"), indent=1)

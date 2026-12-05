# Round 5h copy of t1_depth15_s42.py (expert_tests); output redirected to COSMO_RUNS/analysis_v52/round5/expert_tests.
"""Seed 42: whole-satellite in-sphere estimator at fixed depth 15 (satellites with s_n >= M_hm/15 subtracted,
others counted with the central), 128^3 (T=200) vs 256^3/L20 (T=1600), R = f r200m(CDM). Read-only."""
import os, numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "t1_aperture_profile.py")).read().split("res = {}")[0]
exec(src)
def member_T(M, G, sub_of, grp_of, g, R, T):
    c = M.h_pos[g]; idx, _, _ = G.around(c, R)
    so, go = sub_of[idx], grp_of[idx]
    incl = float(((go == g) & (so >= 0)).sum())
    sats = np.where((M.s_gid == g) & ~M.s_cen & (M.s_n >= T * (1 - 1e-4)))[0]
    if len(sats):
        dv = (M.s_pos[sats] - c + M.box / 2) % M.box - M.box / 2
        sel = sats[np.sqrt((dv ** 2).sum(1)) < R] if R < 1e9 else sats
        n_in = np.array([(so == s).sum() for s in sel], float)
        return incl - n_in.sum(), incl + (M.s_n[sel] - n_in).sum()
    return incl, incl
import json
D15 = {}
for cn, wn, T in (("cdm_s42", "wdm3000_s42", 200.0), ("cdm_n256_v5", "wdm3000_n256_v5", 1600.0)):
    C = io3.load(os.path.join(R3, cn, "finder"), cn); W = io3.load(os.path.join(R3, wn, "finder"), wn)
    P = d3.prepare(C, W, cfg); iw, ic = P["iw"], P["ic"]
    k = d3.window_mask(W.h_nfof[iw], C.h_nfof[ic], W.mhm, cfg); aw, bc = iw[k], ic[k]
    sc, gc = C.maps(); sw, gw = W.maps()
    GC = d3.Grid(d3.read_positions(os.path.join(R3, cn)), C.box); GW = d3.Grid(d3.read_positions(os.path.join(R3, wn)), W.box)
    for f in (0.5, 1.0, 1.5, 2.0):
        lr = []
        for a_, b_ in zip(aw, bc):
            R = f * C.h_r200m[b_]
            ec, nc = member_T(C, GC, sc, gc, b_, R, T); ew, nw = member_T(W, GW, sw, gw, a_, R, T)
            lr.append(np.log(ew / nw) - np.log(ec / nc))
        lr = np.array(lr)
        print(f"{cn} depth15 T={T:g} R={f} r200m: median {np.exp(np.median(lr)):.4f} mean {np.exp(lr.mean()):.4f} n={len(lr)}", flush=True)
        D15.setdefault(cn, {})[str(f)] = dict(median=float(np.exp(np.median(lr))), mean=float(np.exp(lr.mean())), n=int(len(lr)), T=T)
OUTD = os.path.join(os.environ.get("COSMO_RUNS", r"C:\cosmo-runs"), "analysis_v52", "round5", "expert_tests")
json.dump(D15, open(os.path.join(OUTD, "t1_depth15_s42.json"), "w"), indent=1)

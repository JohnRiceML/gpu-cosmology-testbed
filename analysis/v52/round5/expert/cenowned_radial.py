# Round 5h copy of cenowned_radial.py (expert_tests); output redirected to COSMO_RUNS/analysis_v52/round5/expert_tests.
"""Read-only: where do AHF 'central-owned' CDM subhaloes (VescTune 1.5) sit, and do they carry a core
that our finder also identifies? Window CDM groups of the M_hm=3000 pairs, five seeds.
Per AHF subhalo (>=20 particles, direct kid of the AHF central of a window group):
 d/r200 (AHF host r200 from mhalo), npart, owner class, fraction of particles in our central,
 fraction in our single best satellite, fraction beyond a point-mass Jacobi radius
 r_J = d (m / (3 M_host(<d)))^(1/3), and the VescTune-1.0 fate (best-overlap kid of the same host).
Writes only to the scratchpad."""
import os, sys, math, json
import numpy as np
AN = r"C:\Users\ricej\OneDrive\Documents\RustGames\gpu-cosmology-testbed\analysis"
sys.path.insert(0, os.path.join(AN, "ahf"))
import ahf_crosscheck as X
from v51lib import d3
from v3dlib import io as io3
RHO_C = 2.775366e11
OUT = os.path.join(os.environ.get("COSMO_RUNS", r"C:\cosmo-runs"), "analysis_v52", "round5", "expert_tests")
rows = []
cfg = d3.Cfg()
for seed, runs in sorted(X.runs_3d(r"C:\cosmo-runs\exp-3d").items()):
    cname, cf, _ = [r for r in runs if r[2] == 0][0]
    wname, wf, mhm = [r for r in runs if r[2] == 3000][0]
    C = io3.load(cf, cname); W = io3.load(wf, wname)
    P = d3.prepare(C, W, cfg)
    iw, ic = P["iw"], P["ic"]
    k = d3.window_mask(W.h_nfof[iw], C.h_nfof[ic], mhm, cfg)
    bc = np.unique(ic[k])
    sub_of, grp_of = C.maps()
    pos = d3.read_positions(os.path.dirname(cf))
    A15 = X.AHF(os.path.join(r"D:\cargo-target\tmp\ahf\npz", cname + ".npz"))
    A10 = X.AHF(os.path.join(r"D:\cargo-target\tmp\ahf\npz_vesc10", cname + ".npz"))
    q15 = X.group_quantities(A15, C, [20.0]); q10 = X.group_quantities(A10, C, [20.0])
    for g in bc:
        i = int(q15["row"][g]); i10 = int(q10["row"][g])
        if i < 0:
            continue
        cs = int(C.h_central[g])
        host = A15.members(i)
        r200 = (A15.mhalo[i] / (4 / 3 * math.pi * 200 * RHO_C)) ** (1 / 3)
        hp = pos[host]
        dh = (hp - A15.pos[i] + C.box / 2) % C.box - C.box / 2
        rh = np.sqrt((dh ** 2).sum(1))
        sats = set(np.where((C.s_gid == g) & ~C.s_cen)[0].tolist())
        for kk in A15.kids.get(i, []):
            if A15.npart[kk] < 20:
                continue
            m = A15.members(kk)
            o = sub_of[m]; oo = o[o >= 0]
            if not oo.size:
                cls = "unbound"
            else:
                v, c = np.unique(oo, return_counts=True)
                s = int(v[np.argmax(c)])
                cls = "central" if s == cs else ("sat" if s in sats else "other")
            f_cen = float((o == cs).mean())
            satv = o[(o >= 0) & (o != cs)]
            f_bestsat = float(np.unique(satv, return_counts=True)[1].max() / len(m)) if satv.size else 0.0
            dv = (A15.pos[kk] - A15.pos[i] + C.box / 2) % C.box - C.box / 2
            d = float(np.sqrt((dv ** 2).sum()))
            Mh = max(float((rh < d).sum()), 1.0)
            rJ = d * (len(m) / (3 * Mh)) ** (1 / 3)
            sp = (pos[m] - A15.pos[kk] + C.box / 2) % C.box - C.box / 2
            rs = np.sqrt((sp ** 2).sum(1))
            f_out = float((rs > rJ).mean())
            # fate at 1.0
            best, bn = -1, 0
            for k2 in (A10.kids.get(i10, []) if i10 >= 0 else []):
                n_ = int(np.isin(A10.members(k2), m).sum())
                if n_ > bn:
                    best, bn = k2, n_
            cls10 = "gone"
            n10 = 0
            if best >= 0 and A10.npart[best] >= 20:
                m10 = A10.members(best); n10 = len(m10)
                o10 = sub_of[m10]; o10 = o10[o10 >= 0]
                if o10.size:
                    v_, c_ = np.unique(o10, return_counts=True); s_ = int(v_[np.argmax(c_)])
                    cls10 = "central" if s_ == cs else ("sat" if s_ in sats else "other")
            rows.append(dict(seed=seed, g=int(g), n15=int(A15.npart[kk]), n10=int(n10), cls15=cls, cls10=cls10,
                             d_r200=d / r200, f_cen=f_cen, f_bestsat=f_bestsat, f_beyond_rJ=f_out,
                             rJ_r200=rJ / r200))
json.dump(rows, open(os.path.join(OUT, "cenowned_radial.json"), "w"), indent=0)
import collections
def summ(sel, name):
    if not sel:
        print(name, "none"); return
    a = lambda k: np.array([r[k] for r in sel])
    print(f"{name}: n={len(sel)} d/r200 med {np.median(a('d_r200')):.2f} [16-84 {np.percentile(a('d_r200'),16):.2f},{np.percentile(a('d_r200'),84):.2f}]"
          f" npart med {np.median(a('n15')):.0f}  f_cen med {np.median(a('f_cen')):.2f}  f_bestsat med {np.median(a('f_bestsat')):.2f}"
          f" (n with f_bestsat>0.2: {(a('f_bestsat')>0.2).sum()})  f_beyond_rJ med {np.median(a('f_beyond_rJ')):.2f}  shrink n10/n15 med {np.median(a('n10')/a('n15')):.2f}")
cen = [r for r in rows if r["cls15"] == "central"]
print("central-owned at 1.5:", len(cen), collections.Counter(r["cls10"] for r in cen))
summ([r for r in cen if r["cls10"] == "central"], "  survive as central-owned")
summ([r for r in cen if r["cls10"] == "sat"], "  -> sat-owned at 1.0")
summ([r for r in cen if r["cls10"] not in ("central", "sat")], "  gone/other")
summ([r for r in rows if r["cls15"] == "sat"], "sat-owned at 1.5 (reference)")

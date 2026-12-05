#!/usr/bin/env python
r"""Round 5f: the central-owned AHF subhaloes of Section 6.7 (M_hm = 3000, five 128^3 seeds), object by object.

Selection exactly as aperture_check.gap_accounting: FoF-window central pairs with an AHF host in both members;
for each CDM group, the direct subhaloes (npart >= 20) of its AHF central host; an AHF subhalo is
"central-owned" when the majority of its particles that lie in one of our subhaloes lie in our central.
For each central-owned subhalo (VescTune 1.5 catalogue) we count
  - whether it contains particles of one of our satellites of the same group, and the largest fraction of its
    particles in a single satellite;
  - its VescTune 1.0 counterpart: the 1.0 subhalo (npart >= 20) of the same group's AHF host that shares most of
    its particles; the counterpart's owner class (central / satellite / other), or "gone" if none shares any.
Reads the existing reduced AHF catalogues (npz) and our finder output; AHF is not run.

    python central_owned_overlap.py [--root3d C:\cosmo-runs\exp-3d]
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ahf"))
import ahf_crosscheck as X  # noqa: E402
from v51lib import d3  # noqa: E402
from v3dlib import io as io3  # noqa: E402

RUNS = os.environ.get("COSMO_RUNS", r"C:\cosmo-runs")
AHFD = os.environ.get("COSMO_AHF", r"D:\cargo-target\tmp\ahf")


def owner(ids, sub_of, cs, gsats):
    o = sub_of[ids]; o = o[o >= 0]
    if not o.size:
        return "unbound", None
    v, c = np.unique(o, return_counts=True)
    s = int(v[np.argmax(c)])
    return ("central" if s == cs else ("satellite" if s in gsats else "other")), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root3d", default=os.path.join(RUNS, "exp-3d"))
    ap.add_argument("--a15", default=os.path.join(AHFD, "npz"))
    ap.add_argument("--a10", default=os.path.join(AHFD, "npz_vesc10"))
    ap.add_argument("--out", default=os.path.join(RUNS, "analysis_v52", "round5", "central_owned_overlap.json"))
    a = ap.parse_args()
    cfg = d3.Cfg()
    objs = []
    for seed, runs in sorted(X.runs_3d(a.root3d).items()):
        cname, cf, _ = [r for r in runs if r[2] == 0][0]
        wname, wf, mhm = [r for r in runs if r[2] == 3000][0]
        C, W = io3.load(cf, cname), io3.load(wf, wname)
        A15c, A10c = X.AHF(os.path.join(a.a15, cname + ".npz")), X.AHF(os.path.join(a.a10, cname + ".npz"))
        A15w = X.AHF(os.path.join(a.a15, wname + ".npz"))
        q15c, q10c = X.group_quantities(A15c, C, [20.0]), X.group_quantities(A10c, C, [20.0])
        q15w = X.group_quantities(A15w, W, [20.0])
        P = d3.prepare(C, W, cfg)
        iw, ic = P["iw"], P["ic"]
        k = d3.window_mask(W.h_nfof[iw], C.h_nfof[ic], mhm, cfg)
        aw, bc = iw[k], ic[k]
        ok = (q15w["row"][aw] >= 0) & (q15c["row"][bc] >= 0)
        bc = bc[ok]
        sub_of, grp_of = C.maps()
        for g in np.unique(bc):
            i15, i10 = int(q15c["row"][g]), int(q10c["row"][g])
            cs = int(C.h_central[g])
            gsats = set(np.where(C.s_gid == g)[0].tolist()) - {cs}
            for kk in A15c.kids.get(i15, []):
                if A15c.npart[kk] < 20:
                    continue
                m15 = A15c.members(kk)
                cls, _ = owner(m15, sub_of, cs, gsats)
                if cls != "central":
                    continue
                so = sub_of[m15]
                sat = np.array([s_ in gsats for s_ in so.tolist()])
                fmax = 0.0
                if sat.any():
                    v, c = np.unique(so[sat], return_counts=True)
                    fmax = float(c.max()) / len(m15)
                best, bn = -1, 0
                for k2 in (A10c.kids.get(i10, []) if i10 >= 0 else []):
                    if A10c.npart[k2] < 20:
                        continue
                    n_ = int(np.isin(A10c.members(k2), m15).sum())
                    if n_ > bn:
                        best, bn = k2, n_
                if best < 0:
                    cls10, n10 = "gone", 0
                else:
                    cls10, _ = owner(A10c.members(best), sub_of, cs, gsats)
                    n10 = int(A10c.npart[best])
                objs.append(dict(seed=int(seed), group=int(g), n15=int(A15c.npart[kk]), has_our_satellite=bool(sat.any()),
                                 max_frac_in_one_satellite=fmax, owner10=cls10, n10=n10, shared10=int(bn)))
        print(f"seed {seed}: {sum(o['seed'] == seed for o in objs)} central-owned", flush=True)
    summ = dict(n=len(objs), n_with_our_satellite=sum(o["has_our_satellite"] for o in objs),
                n_ge20pc_in_one_satellite=sum(o["max_frac_in_one_satellite"] >= 0.2 for o in objs),
                owner10={c: sum(o["owner10"] == c for o in objs) for c in sorted(set(o["owner10"] for o in objs))})
    res = dict(meta=dict(note=__doc__.split("\n\n")[0]), summary=summ, objects=objs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(summ)
    print("written", a.out)


if __name__ == "__main__":
    main()

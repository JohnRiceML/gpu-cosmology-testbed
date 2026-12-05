#!/usr/bin/env python
r"""Round 5e: where do the particles go that the seed-42 central-owned AHF subhaloes lose between VescTune 1.5
and 1.0? Reads the existing reduced AHF catalogues (npz, VescTune 1.5 and 1.0; AHF is not run) and our seed-42
CDM finder output. For each AHF subhalo (>= 20 particles) whose host is the AHF central of one of our groups and
whose particles are mostly in that group's central subhalo (the "central-owned" class of aperture_check.py), the
VescTune 1.0 counterpart is the 1.0 subhalo of the same host sharing most particles. Particles lost are classified
by our finder: our central, one of our satellites, or not in any of our subhaloes (unbound / FoF-only). Particles
kept by the subhalo but no longer in AHF's host are counted separately.

    python vesc_shed_s42.py [--run C:\cosmo-runs\exp-3d\cdm_s42\finder]
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ahf"))
import ahf_crosscheck as X  # noqa: E402
from v3dlib import io as io3  # noqa: E402

RUNS = os.environ.get("COSMO_RUNS", r"C:\cosmo-runs")
AHFD = os.environ.get("COSMO_AHF", r"D:\cargo-target\tmp\ahf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(RUNS, "exp-3d", "cdm_s42", "finder"))
    ap.add_argument("--a15", default=os.path.join(AHFD, "npz", "cdm_s42.npz"))
    ap.add_argument("--a10", default=os.path.join(AHFD, "npz_vesc10", "cdm_s42.npz"))
    ap.add_argument("--out", default=os.path.join(RUNS, "analysis_v52", "round5", "vesc_shed_s42.json"))
    a = ap.parse_args()
    C = io3.load(a.run, "cdm_s42")
    sub_of, grp_of = C.maps()
    A15, A10 = X.AHF(a.a15), X.AHF(a.a10)
    q15 = X.group_quantities(A15, C, [20.0])
    q10 = X.group_quantities(A10, C, [20.0])
    rows = []
    for g in np.where(q15["row"] >= 0)[0]:
        i15, i10 = int(q15["row"][g]), int(q10["row"][g])
        cs = int(C.h_central[g])
        host15 = A15.members(i15)
        host10 = A10.members(i10) if i10 >= 0 else np.zeros(0, np.int64)
        for k in A15.kids.get(i15, []):
            if A15.npart[k] < 20:
                continue
            m15 = A15.members(k)
            o = sub_of[m15]; o = o[o >= 0]
            if not o.size:
                continue
            v, c = np.unique(o, return_counts=True)
            if int(v[np.argmax(c)]) != cs:
                continue
            best, bn = -1, 0
            for k2 in (A10.kids.get(i10, []) if i10 >= 0 else []):
                n_ = int(np.isin(A10.members(k2), m15).sum())
                if n_ > bn:
                    best, bn = k2, n_
            m10 = A10.members(best) if best >= 0 else np.zeros(0, np.int64)
            lost = np.setdiff1d(m15, m10)
            so = sub_of[lost]
            o10 = sub_of[m10]; o10 = o10[o10 >= 0]
            own10 = None
            if o10.size:
                v_, c_ = np.unique(o10, return_counts=True)
                s_ = int(v_[np.argmax(c_)])
                own10 = "central" if s_ == cs else "satellite"
            rows.append(dict(group=int(g), n15=int(A15.npart[k]), n10=int(len(m10)), shared=int(bn),
                             lost=int(len(lost)), lost_our_central=int((so == cs).sum()), lost_our_satellites=int(((so >= 0) & (so != cs)).sum()),
                             lost_not_in_our_subhaloes=int((so < 0).sum()),
                             kept_but_outside_ahf_host_1p0=int((~np.isin(m10, host10)).sum()),
                             owner10=own10, owner10_is_central=(own10 == "central") if own10 else None))
    res = dict(meta=dict(note=__doc__.split("\n\n")[0], a15=a.a15, a10=a.a10), objects=sorted(rows, key=lambda r: -r["n15"]))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for r in res["objects"]:
        print(r)
    print("written", a.out)


if __name__ == "__main__":
    main()

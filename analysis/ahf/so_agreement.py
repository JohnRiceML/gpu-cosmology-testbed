#!/usr/bin/env python
r"""Per-halo agreement of AHF and subfind3d spherical-overdensity masses (paper v5.2, Section 6.7).

For each run, groups with N_FoF >= 300 that have an AHF central: AHF M200c / subfind3d M200c.
Writes <out>/so_agreement.json.   python so_agreement.py [--ahf DIR] [--out DIR]
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import ahf_crosscheck as X  # noqa: E402
from v3dlib import io as io3  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ahf", default=r"D:\cargo-target\tmp\ahf\npz")
    ap.add_argument("--root3d", default=r"C:\cosmo-runs\exp-3d")
    ap.add_argument("--out", default=r"D:\cargo-target\tmp\ahf\out")
    a = ap.parse_args()
    out = {}
    for seed, runs in sorted(X.runs_3d(a.root3d).items()):
        for name, f, mhm in runs:
            M = io3.load(f, name)
            q = X.group_quantities(X.AHF(os.path.join(a.ahf, name + ".npz")), M, [20.0])
            big = M.h_nfof >= 300
            k = big & (q["row"] >= 0)
            r = q["m200c"][k] / M.h_m200c[k]
            out[name] = dict(n=int(k.sum()), frac_with_ahf_central=float(k.sum() / max(big.sum(), 1)),
                             median=float(np.median(r)), p16=float(np.percentile(r, 16)), p84=float(np.percentile(r, 84)))
            print(name, out[name], flush=True)
    json.dump(out, open(os.path.join(a.out, "so_agreement.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

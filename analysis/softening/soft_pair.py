#!/usr/bin/env python
r"""Softening test: run the paper's 3D pair analysis (d3: C1 double ratios, C2 depth tests, satellite
rows, C4 M200c/concentration diagnostics) on one CDM/WDM pair and write a compact JSON.

    python soft_pair.py --cdm FINDER_DIR --cdm-run RUN_DIR --wdm FINDER_DIR --wdm-run RUN_DIR
                        --label eps15_wdm3000 --out OUT.json

RUN_DIR must contain snap_a1.0000.bin (for C4). Same estimators and configuration as run_v51.py.
"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "v51"))
sys.path.insert(0, os.path.join(HERE, "..", "v3d"))
import numpy as np  # noqa: E402
from v51lib import d3  # noqa: E402
from v3dlib import io as io3  # noqa: E402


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


def main():
    ap = argparse.ArgumentParser()
    for k in ("--cdm", "--cdm-run", "--wdm", "--wdm-run", "--label", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    t0 = time.time()
    cfg = d3.Cfg()
    C = io3.load(a.cdm, "cdm")
    W = io3.load(a.wdm, "wdm")
    P = d3.prepare(C, W, cfg)
    r = dict(label=a.label, M_hm=W.mhm, eps=W.eps, eps_cdm=C.eps, n_groups=dict(cdm=len(C.h_nfof), wdm=len(W.h_nfof)),
             n_subs=dict(cdm=len(C.s_n), wdm=len(W.s_n)), match_info=P["match_info"])
    r["c1"] = d3.field_double_ratios(P, cfg, a.label)
    r["c2"] = d3.depth_tests(P, cfg, a.label)
    r["sub"] = d3.sub_same_objects(C, W, cfg, a.label)
    r["c4"] = d3.m200c_diagnostics(P, cfg, a.cdm_run, a.wdm_run, {}, a.label)
    r["seconds"] = time.time() - t0
    json.dump(jsonable(r), open(a.out, "w"), indent=1)
    c1 = r["c1"]["excl_over_fof"]
    print(f"{a.label}: eps={W.eps:.5f} pairs={r['c1']['n_pairs']} excl/fof median {c1.get('ratio')} mean {c1.get('gmean')} "
          f"m200c/fof {r['c1']['m200c_over_fof'].get('ratio')} ({r['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

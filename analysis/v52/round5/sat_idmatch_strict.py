#!/usr/bin/env python
r"""Round 5 (referee R1 issue 2, v52d): stricter particle-ID matching for the 3D satellite pairs of Table 7.

The production matcher (v3dlib.match.match) pairs a WDM satellite branch with the CDM branch sharing the most of
its 20 most-bound tracer IDs, accepting >= 2 shared. For every Table 7 pair (satellites_timing/pairs.npz) this
script recounts the shared tracer IDs and tests whether the match is mutual (the CDM branch's best WDM branch,
by the same rule, is the WDM branch). It then re-evaluates the Table 7 quantities with the Table 7 estimator
(satellites_timing.cm) on ID-matched pairs with >= 2 (production), >= 5 and >= 10 shared IDs, and >= 10 and
mutual, plus the pooled 128^3 timing correlation and the asynchronous pre-infall FoF excess.

Read-only on the run directories.
    python timing ... sat_idmatch_strict.py [--root C:\cosmo-runs\exp-3d] [--out C:\cosmo-runs\analysis_v52\round5]
"""
import argparse, json, os, sys, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import satellites_timing as stm  # noqa: E402
from v3dlib import io as io3  # noqa: E402
from v4lib.matching import _shared_best  # noqa: E402

RUNS = os.environ.get("COSMO_RUNS", r"C:\cosmo-runs")


def shared_counts(P, root):
    n = len(P["w_branch"])
    nsh = np.zeros(n, np.int64)
    mutual = np.zeros(n, bool)
    for tag in ("L20", "L40"):
        for sd in np.unique(P["seed"][P["suite"] == tag]):
            cname = "cdm_L40" if tag == "L40" else f"cdm_s{sd}"
            C = io3.load(os.path.join(root, cname, "finder"), cname)
            for m in (300, 1000, 3000):
                k = np.where((P["suite"] == tag) & (P["seed"] == sd) & (P["mhm"] == m))[0]
                if len(k) == 0:
                    continue
                wname = f"wdm{m}_L40" if tag == "L40" else f"wdm{m}_s{sd}"
                W = io3.load(os.path.join(root, wname, "finder"), wname)
                for i in k:
                    a = W.b_tr[P["w_branch"][i]]; b = C.b_tr[P["c_branch"][i]]
                    a = a[a >= 0]; b = b[b >= 0]
                    nsh[i] = len(np.intersect1d(a, b))
                best, _ = _shared_best(C.b_tr[P["c_branch"][k]], W.b_tr, W.b_mpeak)
                mutual[k] = best == P["w_branch"][k]
                print(f"  {tag} seed {sd} M_hm {m}: {len(k)} pairs", flush=True)
    return nsh, mutual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(RUNS, "exp-3d"))
    ap.add_argument("--st", default=os.path.join(RUNS, "analysis_v52", "satellites_timing"))
    ap.add_argument("--out", default=os.path.join(RUNS, "analysis_v52", "round5"))
    a = ap.parse_args()
    P = dict(np.load(os.path.join(a.st, "pairs.npz")))
    P["c_host"] = np.load(os.path.join(a.st, "hosts.npz"))["c_host"]
    cache = os.path.join(a.out, "sat_idmatch_nshared.npz")
    if os.path.isfile(cache):
        z = np.load(cache); nsh, mutual = z["nsh"], z["mutual"]
    else:
        nsh, mutual = shared_counts(P, a.root)
        np.savez_compressed(cache, nsh=nsh, mutual=mutual)
    ids = P["ids"].astype(bool)
    dsnap = np.log(P["aw"] / P["ac"]) / stm.DLNA_SNAP
    sync = np.abs(dsnap) <= 1 + 1e-6
    dt = stm.t_of_a(P["aw"]) - stm.t_of_a(P["ac"])
    okinf = (P["aw"] > 0) & (P["ac"] > 0) & np.isfinite(P["lr_excl_a1_over_excl_pre"])
    strata = {"id_ge2": ids & (nsh >= 2), "id_ge5": ids & (nsh >= 5), "id_ge10": ids & (nsh >= 10),
              "id_ge10_mutual": ids & (nsh >= 10) & mutual, "id_mutual": ids & mutual}
    res = dict(meta=dict(rule="nsh = shared most-bound tracer IDs (of 20) between the paired WDM and CDM branches; "
                              "mutual = the CDM branch's best WDM branch by shared IDs is the paired branch",
                         check_ids_imply_ge2=bool((nsh[ids] >= 2).all()),
                         fallback_nsh_max=int(nsh[~ids].max()) if (~ids).any() else None),
               nsh_hist_ids={str(v): int(c) for v, c in zip(*np.unique(nsh[ids], return_counts=True))},
               cells={}, pooled={})
    for tag in ("L20", "L40"):
        for m in (300.0, 1000.0, 3000.0):
            base = (P["suite"] == tag) & (P["mhm"] == m) & okinf
            cell = {}
            for sn, sm in strata.items():
                k = base & sm
                d = dict(n=int(k.sum()), n_sync=int((k & sync).sum()))
                if k.sum() >= 10:
                    for q in ("excl_pre_over_incl_pre", "excl_a1_over_excl_pre"):
                        sb = P["sub_pre"][k] if q == "excl_pre_over_incl_pre" else None
                        r = stm.cm(P["lr_" + q][k], P["seed"][k], P["unit"][k], sb)
                        d[q] = {x: r.get(x) for x in ("n", "ratio", "lo", "hi", "gmean", "status")}
                    if (k & sync).sum() >= 10:
                        r = stm.cm(P["lr_excl_a1_over_excl_pre"][k & sync], P["seed"][k & sync], P["unit"][k & sync])
                        d["retained_sync"] = {x: r.get(x) for x in ("n", "ratio", "lo", "hi", "gmean", "status")}
                cell[sn] = d
            res["cells"][f"{tag}_{m:g}"] = cell
            # the seed-45 single pair of the L20 1000 ID cell
            if tag == "L20" and m == 1000.0:
                k = np.where(base & ids & (P["seed"] == 45))[0]
                res["L20_1000_seed45"] = [dict(nsh=int(nsh[i]), mutual=bool(mutual[i]),
                                               retained_ratio=float(np.exp(P["lr_excl_a1_over_excl_pre"][i])),
                                               shift_excl_pre=float(np.exp(P["lr_shift_excl_pre"][i])),
                                               shift_excl_a1=float(np.exp(P["lr_shift_excl_a1"][i])),
                                               shift_fof_pre=float(np.exp(P["lr_shift_fof_pre"][i])),
                                               dt_gyr=float(dt[i])) for i in k]
    later = P["aw"] > P["ac"]
    for tag in ("L20", "L40"):
        for sn, sm in strata.items():
            k = (P["suite"] == tag) & okinf & sm
            x, y = P["lr_excl_a1_over_excl_pre"][k], dt[k]
            d = dict(n=int(k.sum()))
            if k.sum() >= 8:
                d["rho"] = stm.spearman(x, y)
                d["rho_boot"] = stm.boot_stat(lambda i: stm.spearman(x[i], y[i]), P["seed"][k], P["c_host"][k],
                                              key=zlib.crc32((tag + sn + "r5").encode()))
                d["rho_boot_p2"] = stm.boot_p2(d["rho_boot"])
            ka = k & ~sync & later
            d["async_wdm_later"] = dict(n=int(ka.sum()),
                                        gmean_shift_fof_pre=float(np.exp(P["lr_shift_fof_pre"][ka].mean())) if ka.any() else None,
                                        gmean_retention=float(np.exp(P["lr_excl_a1_over_excl_pre"][ka].mean())) if ka.any() else None)
            res["pooled"][f"{tag}_{sn}"] = d
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "sat_idmatch_strict.json"), "w"), indent=1, default=float)
    for c, v in res["cells"].items():
        print(c, {s: (v[s]["n"], round(v[s]["excl_a1_over_excl_pre"]["ratio"], 3) if "excl_a1_over_excl_pre" in v[s] else None) for s in v})
    for c, v in res["pooled"].items():
        print(c, v["n"], round(v.get("rho", float("nan")), 3), v.get("rho_boot_p2"), v["async_wdm_later"])
    print("seed45", res["L20_1000_seed45"])
    print("written", os.path.join(a.out, "sat_idmatch_strict.json"))


if __name__ == "__main__":
    main()

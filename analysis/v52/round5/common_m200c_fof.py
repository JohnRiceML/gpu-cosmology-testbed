#!/usr/bin/env python
r"""Round 5 (v52c, M3.3): M200c/FoF WDM/CDM double ratio on the CDM haloes common to the 128^3 seed-42 and 256^3/L20
pair samples (M_hm = 3000 in 128^3 particles), next to the full samples.

Reuses resolution_split.pairs_for (FoF-window central pairs, d3.Cfg defaults) and the Lagrangian 128 -> 256 match stored in
C:\cosmo-runs\analysis_v52\resolution\fsub_diag.json (rows with in_256_window = True; the same selection as cmd_common, which
wrote common_haloes_split.json). M200c is the catalogue h_m200c of the subfind3d finder outputs (no snapshot needed).
Estimator: es.double_ratio (median, 16-84 = wider of object and block bootstrap, mean = exp<ln r>), as in Table 6.

    python common_m200c_fof.py [--root3d C:\cosmo-runs\exp-3d] [--res C:\cosmo-runs\analysis_v52\resolution]
                               [--out C:\cosmo-runs\analysis_v52\round5]
"""
import argparse, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "v51"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "v4"))
import numpy as np  # noqa: E402
import resolution_split as rs  # noqa: E402
from v51lib import d3, estimators as es  # noqa: E402
from v4lib import stats as st4  # noqa: E402

KEYS = ("n", "n_units", "ratio", "lo", "hi", "lo95", "hi95", "gmean", "gmean_lo", "gmean_hi", "mean_ln", "frac_gt_1", "sign_test_p")


def dr(aW, bW, aC, bC, u, label, cfg):
    rng = st4.rng_for(cfg.seed, f"round5|{label}")
    d = es.double_ratio(aW, bW, aC, bC, rng, cfg.n_boot, u)
    out = {k: d.get(k) for k in KEYS}
    out["obj_boot_16_84"] = [d["boot"]["obj"]["lo"], d["boot"]["obj"]["hi"]] if "boot" in d else None
    out["block_boot_16_84"] = [d["boot"]["block"]["lo"], d["boot"]["block"]["hi"]] if "block" in d.get("boot", {}) else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root3d", default=r"C:\cosmo-runs\exp-3d")
    ap.add_argument("--res", default=r"C:\cosmo-runs\analysis_v52\resolution")
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52\round5")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = d3.Cfg()
    fd = json.load(open(os.path.join(a.res, "fsub_diag.json")))
    match = [r for r in fd["match_128_to_256"] if r.get("in_256_window")]
    g128_of_256 = {int(r["g256"]): int(r["g128"]) for r in match}
    keep128 = {int(r["g128"]) for r in match}
    keep256 = set(g128_of_256)
    cache = rs.Cache(a.root3d)
    out, per = {}, {}
    for lab, cname, wname, keep in (("128_s42", "cdm_s42", "wdm3000_s42", keep128), ("256_L20", "cdm_n256_v5", "wdm3000_n256_v5", keep256)):
        C, W, aw, bc, u = rs.pairs_for(cache, cname, wname, cfg)
        lr_all = np.log(W.h_m200c[aw] / C.h_m200c[bc]) - np.log(W.h_nfof[aw] / C.h_nfof[bc])
        per[lab] = {int(g): float(x) for g, x in zip(bc, lr_all)}
        for sel_name, sel in (("all", np.ones(len(bc), bool)), ("common", np.array([int(g) in keep for g in bc])),
                              ("not_common", np.array([int(g) not in keep for g in bc]))):
            A, B, U = aw[sel], bc[sel], u[sel]
            r = dict(n=int(sel.sum()))
            if sel.sum() >= es.MIN_N:
                r["m200c_over_fof"] = dr(W.h_m200c[A], W.h_nfof[A], C.h_m200c[B], C.h_nfof[B], U, f"{lab}|{sel_name}|m200c_fof", cfg)
                r["excl_over_fof"] = dr(W.h_excl[A], W.h_nfof[A], C.h_excl[B], C.h_nfof[B], U, f"{lab}|{sel_name}|excl_fof", cfg)
                r["m200c_over_m200m"] = dr(W.h_m200c[A], W.h_m200m[A], C.h_m200c[B], C.h_m200m[B], U, f"{lab}|{sel_name}|m200c_m200m", cfg)
                r["m200m_over_fof"] = dr(W.h_m200m[A], W.h_nfof[A], C.h_m200m[B], C.h_nfof[B], U, f"{lab}|{sel_name}|m200m_fof", cfg)
            else:
                r["per_halo_m200c_over_fof"] = [float(math.exp(x)) for x in lr_all[sel]]
            out[f"{lab}|{sel_name}"] = r
            print(lab, sel_name, r.get("m200c_over_fof", r.get("per_halo_m200c_over_fof")), flush=True)
        cache.drop()
    # paired per-halo comparison on the common haloes: ln DR(256) - ln DR(128), same CDM halo
    pairs = [(per["128_s42"][g128], per["256_L20"][g256]) for g256, g128 in g128_of_256.items()
             if g128 in per["128_s42"] and g256 in per["256_L20"]]
    x = np.array(pairs)
    d = x[:, 1] - x[:, 0]
    rng = np.random.default_rng(20261130)
    bs = np.array([np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(4000)])
    bm = np.array([np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(4000)])
    out["paired_common"] = dict(
        n=int(len(d)), median_ratio_256_over_128=float(math.exp(np.median(d))),
        median_16_84=[float(math.exp(v)) for v in np.percentile(bs, [16, 84])],
        gmean_ratio_256_over_128=float(math.exp(d.mean())), gmean_16_84=[float(math.exp(v)) for v in np.percentile(bm, [16, 84])],
        n_lower_at_256=int((d < 0).sum()), spearman_128_vs_256=float(np.corrcoef(np.argsort(np.argsort(x[:, 0])), np.argsort(np.argsort(x[:, 1])))[0, 1]),
        per_halo=[dict(g128=g128, g256=g256, dr128=float(math.exp(per["128_s42"][g128])), dr256=float(math.exp(per["256_L20"][g256])))
                  for g256, g128 in g128_of_256.items() if g128 in per["128_s42"] and g256 in per["256_L20"]],
        note="object bootstrap of the paired per-halo log difference")
    out["notes"] = dict(selection="FoF-window central pairs (resolution_split.pairs_for, d3.Cfg defaults); common = CDM halo of the 128^3 "
                        "window matched by Lagrangian lattice to a 256^3/L20 window CDM halo (fsub_diag.json, in_256_window)",
                        m200c_source="subfind3d catalogue h_m200c (finder outputs), no snapshot read",
                        interval="16-84 per cent, wider of object and block (4^3 patch) bootstrap, es.double_ratio, KEYED draws")
    json.dump(rs.jsonable(out), open(os.path.join(a.out, "common_m200c_fof.json"), "w"), indent=1)
    print(json.dumps(rs.jsonable(out["paired_common"]), indent=1)[:1500])


if __name__ == "__main__":
    main()

"""Export the 3D matched CDM-WDM central pairs (the paper's FoF-window rule) for the site.

Reuses the read-only analysis code (analysis/v3d, analysis/v51) on the finder catalogues in
C:/cosmo-runs/exp-3d/<run>/finder and writes site/assets/pairs3d.json:

  suites: {"L20": seeds 42-46 at 128^3/L20, "L40": seed 42 at 256^3/L40}
  per (suite, M_hm) columnar arrays, one entry per window pair:
     seed, ids (1 = matched by particle IDs, 0 = Lagrangian fallback),
     fof_c/w, excl_c/w, incl_c/w, m200c_c/w, m200m_c/w (particles), pos_c/w (Mpc/h, 0.01 precision),
     sats_c/w: satellite bound masses (particles, descending) of each group at a = 1

The script also prints the median / mean double ratio per row so they can be checked against
Table 6 of paper_v51 (they must agree: same rule, same catalogues).

usage: python site/tools/export_pairs.py [--root C:/cosmo-runs/exp-3d]
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(HERE)
REPO = os.path.dirname(SITE)
sys.path.insert(0, os.path.join(REPO, "analysis", "v51"))
sys.path.insert(0, os.path.join(REPO, "analysis", "v3d"))
sys.path.insert(0, os.path.join(REPO, "analysis", "v4"))
from v3dlib import io as io3, match as mt3  # noqa: E402
from v51lib import d3  # noqa: E402

SUITES = {
    "L20": [(s, f"cdm_s{s}", {300: f"wdm300_s{s}", 1000: f"wdm1000_s{s}", 3000: f"wdm3000_s{s}"}) for s in (42, 43, 44, 45, 46)],
    "L40": [(42, "cdm_L40", {300: "wdm300_L40", 1000: "wdm1000_L40", 3000: "wdm3000_L40"})],
}


def pair_rows(C, W, seed, cfg):
    P = d3.prepare(C, W, cfg)
    iw, ic = P["iw"], P["ic"]
    k = d3.window_mask(W.h_nfof[iw], C.h_nfof[ic], W.mhm, cfg)
    a, b = iw[k], ic[k]
    # match method of each WDM central (as in v3dlib.core.field_match)
    wb = W.s_branch[W.h_central[a]]
    _, method, _ = mt3.match(W.b_tr[wb], W.b_mpeak[wb], C.b_tr, C.b_mpeak, C.b_surv, C.n_side, C.box)
    sat_c, sat_w = P["sat_c"], P["sat_w"]

    def sats(gids, masses, g):
        m = masses[gids == g]
        return [int(round(x)) for x in sorted(m, reverse=True)]

    rows = []
    for j, (gw, gc) in enumerate(zip(a, b)):
        rows.append(dict(seed=seed, ids=int(method[j] == mt3.METHOD_IDS),
                         fof_c=int(C.h_nfof[gc]), fof_w=int(W.h_nfof[gw]), excl_c=float(C.h_excl[gc]), excl_w=float(W.h_excl[gw]),
                         incl_c=float(C.h_incl[gc]), incl_w=float(W.h_incl[gw]), m200c_c=float(C.h_m200c[gc]), m200c_w=float(W.h_m200c[gw]),
                         m200m_c=float(C.h_m200m[gc]), m200m_w=float(W.h_m200m[gw]),
                         pos_c=[round(float(x), 3) for x in C.h_pos[gc]], pos_w=[round(float(x), 3) for x in W.h_pos[gw]],
                         sats_c=sats(sat_c[0], sat_c[1], gc), sats_w=sats(sat_w[0], sat_w[1], gw)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\cosmo-runs\exp-3d")
    a = ap.parse_args()
    cfg = d3.Cfg()
    out = dict(note="Matched 3D CDM-WDM central pairs, FoF window [max(1.06 M_hm, 160), 6.67 M_hm) on the geometric-mean FoF mass; "
                    "masses in particles (m_p = 3.18e8 Msun/h)", window=list(cfg.window), m_complete=cfg.m_complete, suites={})
    for suite, runs in SUITES.items():
        out["suites"][suite] = {}
        for seed, cname, wnames in runs:
            C = io3.load(os.path.join(a.root, cname, "finder"), cname)
            for mhm, wname in wnames.items():
                W = io3.load(os.path.join(a.root, wname, "finder"), wname)
                rows = pair_rows(C, W, seed, cfg)
                out["suites"][suite].setdefault(str(mhm), []).extend(rows)
                print(f"{suite} seed {seed} M_hm {mhm}: {len(rows)} pairs", flush=True)
    # columnar + check against the paper
    for suite, models in out["suites"].items():
        for mhm, rows in models.items():
            lr = np.array([np.log(r["excl_w"] / r["fof_w"]) - np.log(r["excl_c"] / r["fof_c"]) for r in rows])
            sub = np.array([(r["incl_w"] > r["excl_w"] + 1e-6) or (r["incl_c"] > r["excl_c"] + 1e-6) for r in rows])
            thr = float(mhm) / 15.0
            def ex(e, s): return e + sum(x for x in s if x < thr * (1 - 1e-4))
            lr15 = np.array([np.log(ex(r["excl_w"], r["sats_w"]) / r["fof_w"]) - np.log(ex(r["excl_c"], r["sats_c"]) / r["fof_c"]) for r in rows])
            print(f"CHECK {suite} M_hm={mhm}: n={len(rows)} median={np.exp(np.median(lr)):.4f} mean={np.exp(lr.mean()):.4f} "
                  f"p_sub={sub.mean():.3f} D15 median={np.exp(np.median(lr15)):.4f} mean={np.exp(lr15.mean()):.4f}")
            models[mhm] = {k: [r[k] for r in rows] for k in rows[0]}
    p = os.path.join(SITE, "assets", "pairs3d.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {p} ({os.path.getsize(p) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()

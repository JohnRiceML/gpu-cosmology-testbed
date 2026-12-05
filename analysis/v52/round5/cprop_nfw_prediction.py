#!/usr/bin/env python
r"""Round 5 (v52c, M3.3): propagate the softening uncertainty of c_W/c_C (about +-0.05, soft_two_seed.md) into the NFW-predicted
M200c/M200m double ratio of Section 6.5.

1. Production runs (128^3/L20 seeds 42-46, 256^3/L40, 256^3/L20): recompute the per-object half-mass NFW concentrations exactly as
   d3.m200c_diagnostics does (same pairs, halo_props, nfw_c_from_rhalf, nfw_m200c_over_m200m, es.combined_median over seeds), check
   that the published pooled values are reproduced, then rescale every WDM concentration by (R + delta) / R, with R the pooled median
   c_W/c_C of that suite and M_hm, so that the median ratio moves by exactly delta = -0.05, -0.025, +0.025, +0.05, and recompute the
   pooled predicted double ratio. Measured values are not changed (softening moves them too: see item 3).
2. Analytic single-halo sensitivity: f(R c_C) / f(c_C) with f = NFW M200c/M200m and c_C the median CDM concentration.
3. Softening runs (exp-3d-soft/results/*eps*_wdm*.json, key c4): per F and seed, c_W/c_C (r_half and Vmax), predicted and measured.

    python cprop_nfw_prediction.py [--root3d C:\cosmo-runs\exp-3d] [--soft C:\cosmo-runs\exp-3d-soft\results]
                                   [--out C:\cosmo-runs\analysis_v52\round5] [--suites 128,L40,256]
"""
import argparse, glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "v51"))
import numpy as np  # noqa: E402
import resolution_split as rs  # noqa: E402
from v51lib import d3, estimators as es  # noqa: E402

DELTAS = (-0.05, -0.025, 0.0, 0.025, 0.05)
SUITES = {
    "128": [(s, f"cdm_s{s}", f"wdm{m}_s{s}", m) for s in (42, 43, 44, 45, 46) for m in (300, 1000, 3000)],
    "L40": [(42, "cdm_L40", f"wdm{m}_L40", m) for m in (300, 1000, 3000)],
    "256": [(42, "cdm_n256_v5", "wdm3000_n256_v5", 24000)],
}
PUBLISHED = {  # analysis_v51/d3_v5_combined.csv: c4 rhalf ratio, predicted, measured (pooled medians)
    "128|300": (0.56335, 0.91269, 0.91266), "128|1000": (0.55863, 0.90439, 0.89869), "128|3000": (0.56621, 0.90965, 0.90446),
    "L40|300": (0.56598, 0.91519, 0.91273), "L40|1000": (0.55191, 0.90797, 0.90886), "L40|3000": (0.57369, 0.91465, 0.90315),
    "256|24000": (0.56629, 0.91669, 0.87357)}


def per_object(cache, cname, wname, cfg):
    C, W, aw, bc, u = rs.pairs_for(cache, cname, wname, cfg)
    cs = {}
    for tag, M, rows, name in (("cdm", C, bc, cname), ("wdm", W, aw, wname)):
        pos = d3.read_positions(os.path.join(cache.root, name))
        G = d3.Grid(pos, M.box, cell=0.5)
        props = [d3.halo_props(G, None, int(g), M.h_pos[g], M.h_r200c[g], M.h_m200c[g], M.eps, M.omega_m) for g in rows]
        cs[tag] = np.array([p.get("c_nfw_rhalf", np.nan) for p in props], float)
        cs[tag + "_recount"] = np.array([p.get("m200c_recount_over_cat") if p.get("m200c_recount_over_cat") is not None else np.nan
                                         for p in props], float)
        del G, pos
    meas = np.log(W.h_m200c[aw] / W.h_m200m[aw]) - np.log(C.h_m200c[bc] / C.h_m200m[bc])
    return dict(cw=cs["wdm"], cc=cs["cdm"], units=u, meas=meas, om=float(C.omega_m),
                recount=np.concatenate([cs["cdm_recount"], cs["wdm_recount"]]))


def f_nfw(c, om):
    return np.array([d3.nfw_m200c_over_m200m(x, om) if np.isfinite(x) else np.nan for x in np.atleast_1d(c)])


def comb(groups):
    d = es.combined_median(groups, np.random.default_rng(0), 2000)
    return {k: d.get(k) for k in ("n", "ratio", "lo", "hi", "gmean")}


def production(a, cfg):
    cache = rs.Cache(a.root3d)
    out = {}
    for suite in a.suites.split(","):
        cells = {}
        for seed, cname, wname, mhm in SUITES[suite]:
            print("per-object c:", suite, cname, wname, flush=True)
            cells.setdefault(mhm, []).append((seed, per_object(cache, cname, wname, cfg)))
            cache.drop(keep=(cname,))
        cache.drop()
        for mhm, lst in cells.items():
            key = f"{suite}|{mhm}"
            om = lst[0][1]["om"]
            R = comb([(np.log(o["cw"] / o["cc"]), o["units"]) for _, o in lst])["ratio"]
            meas = comb([(o["meas"], o["units"]) for _, o in lst])
            rec = np.concatenate([o["recount"] for _, o in lst])
            row = dict(seeds=[s for s, _ in lst], n=int(sum(len(o["cw"]) for _, o in lst)), omega_m=om, c_ratio_rhalf=R, measured=meas,
                       median_cdm_c_rhalf=float(np.nanmedian(np.concatenate([o["cc"] for _, o in lst]))),
                       m200c_recount_over_cat_range=[float(np.nanmin(rec)), float(np.nanmax(rec))],
                       published=dict(zip(("c_ratio_rhalf", "predicted", "measured"), PUBLISHED.get(key, (None,) * 3))), shifted={})
            for dl in DELTAS:
                s = (R + dl) / R
                g = [(np.log(f_nfw(o["cw"] * s, om) / f_nfw(o["cc"], om)), o["units"]) for _, o in lst]
                p = comb(g)
                row["shifted"][f"{dl:+.3f}"] = dict(c_ratio=R + dl, predicted=p, pred_minus_measured=p["ratio"] - meas["ratio"])
            row["per_seed"] = []
            for sd, o in lst:
                ok = np.isfinite(o["cw"]) & np.isfinite(o["cc"])
                r_sd = float(np.exp(np.median(np.log(o["cw"][ok] / o["cc"][ok]))))
                ps = {}
                for dl in (-0.05, 0.0, 0.05):
                    lp = np.log(f_nfw(o["cw"][ok] * (r_sd + dl) / r_sd, om) / f_nfw(o["cc"][ok], om))
                    ps[f"{dl:+.3f}"] = float(np.exp(np.median(lp)))
                row["per_seed"].append(dict(seed=sd, n=int(ok.sum()), c_ratio=r_sd, measured=float(np.exp(np.median(o["meas"]))), predicted=ps))
            # analytic single-halo NFW at the median CDM concentration
            cc = row["median_cdm_c_rhalf"]
            fc = d3.nfw_m200c_over_m200m(cc, om)
            row["analytic_single_halo"] = {f"{dl:+.3f}": d3.nfw_m200c_over_m200m((R + dl) * cc, om) / fc for dl in DELTAS}
            out[key] = row
            print(key, f"R={R:.4f} (pub {row['published']['c_ratio_rhalf']}) meas={meas['ratio']:.4f} (pub {row['published']['measured']}) pred "
                  + " ".join(f"{k}:{v['predicted']['ratio']:.4f}" for k, v in row["shifted"].items())
                  + f" (pub {row['published']['predicted']}) recount {row['m200c_recount_over_cat_range']}", flush=True)
    return out


def softening(a):
    rows = []
    for p in sorted(glob.glob(os.path.join(a.soft, "*eps*_wdm*.json"))):
        nm = os.path.basename(p)
        m = re.match(r"(s43)?eps(\d+)_wdm(\d+)\.json", nm)
        if not m:
            continue
        c4 = json.load(open(p)).get("c4", {})
        g = lambda k: (c4.get(k) or {}).get("ratio")
        rows.append(dict(file=nm, seed=43 if m.group(1) else 42, F=int(m.group(2)), M_hm=int(m.group(3)), n=c4.get("n_pairs"),
                         c_ratio_rhalf=g("shift_c_nfw_rhalf"), c_ratio_vmax=g("shift_c_nfw_vmax"),
                         predicted=g("nfw_predicted_m200c_over_m200m_double_ratio"), measured=g("measured_m200c_over_m200m_double_ratio"),
                         predicted_16_84=[(c4.get("nfw_predicted_m200c_over_m200m_double_ratio") or {}).get(k) for k in ("lo", "hi")],
                         measured_16_84=[(c4.get("measured_m200c_over_m200m_double_ratio") or {}).get(k) for k in ("lo", "hi")]))
    for r in rows:
        r["pred_minus_meas"] = r["predicted"] - r["measured"] if r["predicted"] is not None and r["measured"] is not None else None
    summ = {}
    for mhm in (300, 1000, 3000):
        for sd in (42, 43):
            sel = [r for r in rows if r["M_hm"] == mhm and r["seed"] == sd and r["predicted"] is not None]
            if not sel:
                continue
            rng = lambda k: [min(r[k] for r in sel), max(r[k] for r in sel)]
            summ[f"s{sd}|{mhm}"] = dict(F=[r["F"] for r in sel], c_ratio_rhalf_range=rng("c_ratio_rhalf"), c_ratio_vmax_range=rng("c_ratio_vmax"),
                                        predicted_range=rng("predicted"), measured_range=rng("measured"), pred_minus_meas_range=rng("pred_minus_meas"),
                                        max_abs_pred_minus_meas=max(abs(r["pred_minus_meas"]) for r in sel))
    allr = [r for r in rows if r["pred_minus_meas"] is not None]
    summ["all_runs"] = dict(n_runs=len(allr), max_abs_pred_minus_meas=max(abs(r["pred_minus_meas"]) for r in allr),
                            median_abs_pred_minus_meas=float(np.median([abs(r["pred_minus_meas"]) for r in allr])))
    # slope of predicted vs c_ratio_rhalf across all softening runs (how the prediction tracks c in practice)
    x = np.array([r["c_ratio_rhalf"] for r in allr]); y = np.array([r["predicted"] for r in allr]); z = np.array([r["measured"] for r in allr])
    summ["slope_predicted_vs_c_ratio_rhalf"] = float(np.polyfit(x, y, 1)[0])
    summ["slope_measured_vs_c_ratio_rhalf"] = float(np.polyfit(x, z, 1)[0])
    return rows, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root3d", default=r"C:\cosmo-runs\exp-3d")
    ap.add_argument("--soft", default=r"C:\cosmo-runs\exp-3d-soft\results")
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52\round5")
    ap.add_argument("--suites", default="128,L40,256")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = d3.Cfg()
    soft_rows, soft_summ = softening(a)
    print(json.dumps(soft_summ, indent=1), flush=True)
    res = dict(softening_runs=soft_rows, softening_summary=soft_summ)
    res["production"] = production(a, cfg)
    json.dump(rs.jsonable(res), open(os.path.join(a.out, "cprop_nfw_prediction.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

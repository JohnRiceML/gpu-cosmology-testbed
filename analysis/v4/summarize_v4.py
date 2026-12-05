#!/usr/bin/env python
"""Print the headline tables of a results_v4.json (no computation; every number is read).

    python analysis/v4/summarize_v4.py D:\\cosmo-runs\\experiments\\exp-v4\\analysis_v4\\results_v4.json
"""
import json, sys


def f(v, n=3):
    return "  --  " if v is None else f"{v:.{n}f}"


def q(x):
    if x["M"] is None:
        return f"({x['status']})".ljust(22)
    return f"{x['M']:.3f} [{f(x['lo'])},{f(x['hi'])}]".ljust(22)


def main(path):
    r = json.load(open(path, encoding="utf-8"))
    h = r["headline"]
    print("created", r["meta"]["created"], "| seed", r["meta"]["config"]["seed"], "| n_boot", r["meta"]["config"]["n_boot"])
    if "models" in h:
        ks = h["models"]
        print("\n== M50/M_hm (isotonic, 16-84%) per sample, definition and model; then M20 and M80")
        for lev in ("M50", "M20", "M80"):
            print(f"-- {lev}")
            print(" " * 26 + "".join(f"M_hm={k}".ljust(22) for k in ks))
            for s, defs in h["quantiles_M_over_Mhm"].items():
                for d, v in defs.items():
                    print(f"{s:10s}{d:15s} " + "".join(q(v[k][lev]) if k in v else " " * 22 for k in ks))
        if h.get("M50_systematics_range"):
            print("\n== M50/M_hm analysis systematics: fiducial (0.15 dex, 160 p) | 0.10 dex | 0.20 dex | M_complete 320 | 640")
            for k in ks:
                for s, defs in h["M50_systematics_range"].get(k, {}).items():
                    for d, v in defs.items():
                        if v["fiducial"] is not None and "partner" not in d or (v["fiducial"] is not None and s == "sub_all"):
                            print(f"M_hm={k:6s} {s:10s}{d:14s} {f(v['fiducial'])} | {f(v['bins_0.10dex'])} | {f(v['bins_0.20dex'])} | {f(v['m_complete_320'])} | {f(v['m_complete_640'])}   range [{f(v['min'])},{f(v['max'])}]")
        print("\n== universality: sum of adjacent-model chi2 / shared bins (p); collapse about the mean")
        for s, defs in h["universality_chi2"].items():
            for d, v in defs.items():
                a, b = v["x_le_10"], v["x_le_30"]
                print(f"{s:10s}{d:15s} x<=10: {f(a['chi2'], 1):>7s}/{a['dof']:<3d} p={a['p']!s:9s} collapse {f(a['collapse_chi2'], 1):>7s}/{a['collapse_dof']:<3d} p={a['collapse_p']!s:9s}"
                      f" | x<=30: {f(b['chi2'], 1):>7s}/{b['dof']:<3d} p={b['p']!s:9s}")
        print("\n== per-object median M_WDM/M_CDM, geometric-mean mass above completeness (and in the 1.06-6.67 M_hm window)")
        for k in ks:
            for g, defs in h["per_object_shift_all_above_complete"][k].items():
                print(f"M_hm={k:6s} {g:10s} " + "  ".join(f"{d}: {f(v['median'])}+-{f(v['err'])} (n={v['n']}; win {f(h['per_object_shift_window'][k][g][d]['median'])}+-{f(h['per_object_shift_window'][k][g][d]['err'])}"
                                                           f"{'' if h['per_object_shift_window'][k][g][d]['above_complete'] else '*'})" for d, v in defs.items()))
        print("\n== excess window 1.06-6.67 M_hm: WDM/CDM pooled ratio (t = lower edge raised to completeness)")
        for k in ks:
            for s, defs in h["excess_window_ratio"][k].items():
                print(f"M_hm={k:6s} {s:10s} " + "  ".join(f"{d}: {f(v['ratio'])}+-{f(v['err'])}{'t' if v['truncated'] else ''}" for d, v in defs.items() if "hostnorm" not in d or s != "field"))
        print("\n== upturn minimum (particles) [16-84%], status, M_min/M_lim")
        for k in ks:
            print(f"M_hm={k:6s} " + "  ".join(f"{w.replace('min_', '')}: {f(v['M_min'], 0)} [{f(v['lo'], 0)},{f(v['hi'], 0)}] {v['status']} x{f(v['over_M_lim'], 2)}" for w, v in h["upturn_particles"][k].items()))
        print("scaling with k_peak:", json.dumps({w: {x: v.get(x) for x in ("models", "slope", "slope_err", "m_min_over_m_lim")} for w, v in (h["upturn_scaling_with_k_peak"] or {}).items()}))
        print("\n== joint fits (all models): M50 [16-84], s, beta (95% lower bound)")
        for s, defs in h["joint_fit"].items():
            for d, v in defs.items():
                print(f"{s:10s}{d:15s} M50 {f(v['M50'])} [{f(v['M50_lo'])},{f(v['M50_hi'])}]  s {f(v['s'], 2)} [{f(v['s_lo'], 2)},{f(v['s_hi'], 2)}]  beta {f(v['beta'], 2)} (> {f(v['beta_lower_bound_95_one_sided'], 2)})  chi2 {f(v['chi2'], 1)}/{v['dof']}")
    if "seed_scatter" in h:
        print("\n== seed scatter (3072^2): mean, seed-to-seed sd, sem, n; seed-1 full-resolution value")
        for k, d in h["seed_scatter"].items():
            for n, v in d.items():
                print(f"M_hm={k:5s} {n:36s} {f(v['mean'])} sd {f(v['sd'])} sem {f(v['sem'])} n={v['n']}  seed1@6144: {f(v['seed1_full_res'])}")
    if h.get("seed_universality_summed"):
        print("\n== universality between the two seed-suite models, chi2 summed over seeds (x <= 10); mean ratio difference light - heavy model")
        for s, defs in h["seed_universality_summed"].items():
            for d, u in defs.items():
                e = u["x_le_10"]
                print(f"{s:10s}{d:15s} chi2 {f(e['chi2'], 1):>7s}/{e['dof']!s:4s} p={e['p']!s:10s} seeds={e['n_seeds']}  mean diff {f(e.get('mean_diff_light_minus_heavy'))} +- {f(e.get('mean_diff_sem'))}")
    if "convergence_M50_ratio_to_control" in h:
        print("\n== convergence: M50(variant)/M50(control) +- err (z)")
        for var, a in h["convergence_M50_ratio_to_control"].items():
            for k, b in a.items():
                for s, c in b.items():
                    print(f"{var:9s} M_hm={k:5s} {s:10s} " + "  ".join(f"{d}: {f(v['ratio'])}+-{f(v['err'])}" for d, v in c.items() if "hostnorm" not in d))
    if "upturn_resolution" in h:
        print("\n== upturn vs resolution:", h["upturn_resolution"]["prediction"])
        for x in h["upturn_resolution"]["rows"]:
            print(f"{x['curve']:15s} {x['source']:26s} M_hm(coarse)={x['M_hm_particles_coarse']:<6g} coarse {f(x['coarse_particles'], 0)} p, full {f(x.get('full_particles'), 0)} p ({x.get('full_source')}), "
                  f"mass ratio {f(x.get('mass_ratio_coarse_over_full'), 2)} +- {f(x.get('mass_ratio_err'), 2)}")


if __name__ == "__main__":
    main(sys.argv[1])

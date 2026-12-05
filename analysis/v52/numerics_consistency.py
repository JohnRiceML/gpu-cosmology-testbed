"""Round-3 numerics/consistency checks for paper v5.2 (action list v52b items 4 and 10).

python -I numerics_consistency.py [--a51 DIR] [--val DIR] [--out DIR]

Reads existing outputs only (no simulation):
  1. 2D (seed 1, 6144^2) vs 3D (L40) exclusive-over-inclusive double ratio at the same N_hm (same native depth):
     mean ln r, p_sub and the conditional shift <ln r>_sub = <ln r> / p_sub (pairs without subtraction have r = 1 exactly).
  2. 2D two-point force logs: mesh-only force fraction against the Gaussian-split prediction 1 - exp(-r^2 / (4 r_s^2))
     with r_s = 1.25 h, h = cell of the 4096^2 mesh named in the header; lattice side implied by the header spacing.
  3. 3D block-bootstrap calibration (e5_boot_calibration.csv) with the sampling uncertainty of a seed sd from n seeds.
  4. NFW-predicted vs measured M200c/M200m double ratio: absolute and relative deviations (c4_m200c.csv).
Writes numerics_consistency.json in --out.
"""
import argparse
import csv
import json
import math
import os
import re


def rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def excl_incl(a51):
    c1 = rows(os.path.join(a51, "c1_double_ratios.csv"))
    psub2d = {r["M_hm"]: float(r["p_sub"]) for r in c1 if r["suite"] == "seed1_6144" and r["quantity"] == "excl_over_fof"}
    out = {}
    for r in c1:
        if r["quantity"] != "excl_over_incl" or r["M_hm"] not in ("300", "1000", "3000"):
            continue
        if r["suite"] not in ("seed1_6144", "seed42_n256_L40_v5"):
            continue
        ml = float(r["mean_ln"])
        p = float(r["p_sub"]) if r["p_sub"] else psub2d[r["M_hm"]]
        out.setdefault(r["suite"], {})[r["M_hm"]] = dict(
            n=int(float(r["n"])), median=float(r["ratio"]), gmean=float(r["gmean"]), mean_ln=ml, p_sub=p,
            p_sub_source="c1 excl_over_incl" if r["p_sub"] else "c1 excl_over_fof (same pairs; 2D rows leave p_sub blank)",
            frac_tie=float(r["frac_tie"]), cond_mean_ln=ml / p)
    two, three = out["seed1_6144"], out["seed42_n256_L40_v5"]
    out["cond_ratio_2d_over_L40"] = {m: two[m]["cond_mean_ln"] / three[m]["cond_mean_ln"] for m in two}
    out["mean_ln_ratio_2d_over_L40"] = {m: two[m]["mean_ln"] / three[m]["mean_ln"] for m in two}
    return out


def force_log(path):
    t = open(path, encoding="utf-8").read()
    head = t.splitlines()[0]
    mesh = int(re.search(r"mesh (\d+)\^2", head).group(1))
    h = float(re.search(r"cell h = ([\d.]+)", head).group(1))
    spacing = float(re.search(r"mean spacing ([\d.]+)", head).group(1))
    eps = float(re.search(r"eps = ([\d.]+)", head).group(1))
    rs = 1.25
    tab = []
    for m in re.finditer(r"^\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)\s*$", t, re.M):
        x, tot, mx, mesh_only = (float(m.group(i)) for i in range(1, 5))
        pred = 1.0 - math.exp(-x * x / (4 * rs * rs))
        tab.append(dict(r_over_h=x, p3m_over_exact=tot, max_dev_pct=mx, mesh_only=mesh_only, gauss_pred_rs1p25h=pred,
                        mesh_only_minus_pred=mesh_only - pred))
    box = 2000.0
    peak = max(tab, key=lambda d: d["max_dev_pct"])
    return dict(file=os.path.basename(path), header_mesh=mesh, header_cell_h=h, box_over_mesh=box / mesh,
                header_mean_spacing=spacing, implied_lattice_side=round(box / spacing), eps=eps, eps_over_h=eps / h,
                worst_single_direction=dict(r_over_h=peak["r_over_h"], max_dev_pct=peak["max_dev_pct"],
                                            r_physical=peak["r_over_h"] * h, r_in_rs=peak["r_over_h"] / rs,
                                            r_in_2048_cells=peak["r_over_h"] * h / (box / 2048)),
                max_abs_mesh_only_minus_pred_r_ge_1h=max(abs(d["mesh_only_minus_pred"]) for d in tab if d["r_over_h"] >= 1.0),
                rows=tab)


def calib(a51):
    out = []
    for r in rows(os.path.join(a51, "e5_boot_calibration.csv")):
        n = int(r["n_seeds"])
        out.append(dict(suite=r["suite"], M_hm=int(r["M_hm"]), statistic=r["statistic"], n_seeds=n,
                        ratio=float(r["bootstrap_over_seed_scatter"]),
                        rel_se_of_seed_sd=1.0 / math.sqrt(2.0 * (n - 1))))
    return out


def nfw(a51):
    d = {}
    for r in rows(os.path.join(a51, "c4_m200c.csv")):
        q = r["quantity"]
        if q in ("nfw_predicted_m200c_over_m200m_double_ratio", "measured_m200c_over_m200m_double_ratio"):
            d.setdefault((r["suite"], r["M_hm"]), {})["pred" if q.startswith("nfw") else "meas"] = float(r["ratio"])
    out = []
    for (s, m), v in sorted(d.items()):
        if "pred" in v and "meas" in v and s.endswith("_v5"):
            out.append(dict(suite=s, M_hm=int(m), pred=v["pred"], meas=v["meas"], abs_diff=v["pred"] - v["meas"],
                            rel_diff=v["pred"] / v["meas"] - 1.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a51", default=os.environ.get("COSMO_ANALYSIS_V51", r"C:\cosmo-runs\analysis_v51"))
    ap.add_argument("--val", default=os.environ.get("COSMO_VALIDATION_3D", r"C:\cosmo-runs\exp-3d\validation"))
    ap.add_argument("--out", default=os.environ.get("COSMO_OUT", r"C:\cosmo-runs\analysis_v52\numerics_consistency"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = dict(
        excl_over_incl_2d_vs_L40=excl_incl(a.a51),
        force2d=[force_log(os.path.join(a.val, f)) for f in ("force2d_v4bin_6144_eps0.08.txt", "force2d_v4bin_3072_eps0.04.txt")],
        boot_calibration_3d=[c for c in calib(a.a51) if c["suite"].startswith("3D")],
        boot_calibration_2d=[c for c in calib(a.a51) if c["suite"].startswith("2D")],
        nfw_m200c=nfw(a.a51),
    )
    p = os.path.join(a.out, "numerics_consistency.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    e = res["excl_over_incl_2d_vs_L40"]
    for m in ("300", "1000", "3000"):
        print("excl/incl M_hm=%s: cond <ln r>_sub 2D %.4f  L40 %.4f  ratio %.2f" % (
            m, e["seed1_6144"][m]["cond_mean_ln"], e["seed42_n256_L40_v5"][m]["cond_mean_ln"], e["cond_ratio_2d_over_L40"][m]))
    for fl in res["force2d"]:
        print(fl["file"], "lattice", fl["implied_lattice_side"], "eps", fl["eps"], "worst", fl["worst_single_direction"],
              "max|mesh-pred|", round(fl["max_abs_mesh_only_minus_pred_r_ge_1h"], 5))
    for c in res["boot_calibration_3d"]:
        print("calib", c["M_hm"], c["statistic"], round(c["ratio"], 3), "rel SE of seed sd", round(c["rel_se_of_seed_sd"], 3))
    for n in res["nfw_m200c"]:
        if "L40" in n["suite"]:
            print("nfw", n["suite"], n["M_hm"], "abs %.4f rel %.4f" % (n["abs_diff"], n["rel_diff"]))
    print("wrote", p)


if __name__ == "__main__":
    main()

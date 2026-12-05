#!/usr/bin/env python
r"""Round-3 'resolution' stream: compare the softening-test spread (seed 42, 128^3/L20, eps = (L/n)/F, F = 15, 20, 30, 60;
C:\cosmo-runs\exp-3d-soft\results\eps*_wdm*.json) with the five-seed scatter of the production 128^3/L20 suite
(C:\cosmo-runs\analysis_v51\c1_double_ratios.csv, c2_depth_tests.csv, c2_fsub.csv, d3_seed_mean_scatter.csv).

    python softening_vs_seed.py [--out C:\cosmo-runs\analysis_v52\resolution]
"""
import argparse, csv, json, os
import numpy as np

_RUNS = os.environ.get("COSMO_RUNS", r"C:\cosmo-runs")      # round 4: configurable data root
SOFT = os.path.join(_RUNS, "exp-3d-soft", "results")
A51 = os.path.join(_RUNS, "analysis_v51")
FS = (15, 20, 30, 60)
SEEDS = (42, 43, 44, 45, 46)


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stats(v):
    v = np.array([x for x in v if x is not None], float)
    return dict(values=v.tolist(), mean=float(v.mean()), sd=float(v.std(ddof=1)), min=float(v.min()), max=float(v.max()), n=int(len(v)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52\resolution")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    c1 = rows(os.path.join(A51, "c1_double_ratios.csv"))
    c2 = rows(os.path.join(A51, "c2_depth_tests.csv"))
    cf = rows(os.path.join(A51, "c2_fsub.csv"))

    def seed_c1(m, q, col):
        return [float(r[col]) for s in SEEDS for r in c1 if r["dim"] == "3D" and r["suite"] == f"seed{s}_n128_L20_v5"
                and float(r["M_hm"]) == m and r["quantity"] == q and r[col] != ""]

    def seed_c2(m, col):
        return [float(r[col]) for s in SEEDS for r in c2 if r["dim"] == "3D" and r["suite"] == f"seed{s}_n128_L20_v5"
                and float(r["M_hm_particles"]) == m and r["test"] == "depth_R15"]

    def seed_fsub(m, mu):
        return [float(r["fsub_cdm_mean"]) for s in SEEDS for r in cf if r["dim"] == "3D" and r["suite"] == f"seed{s}_n128_L20_v5"
                and float(r["M_hm_particles"]) == m and r["mu_min"] == f"mu_{mu}"]

    out = {}
    for m in (300, 1000, 3000):
        sj = {F: json.load(open(os.path.join(SOFT, f"eps{F}_wdm{m}.json"))) for F in FS}
        g = lambda F, *ks: (lambda d: d)(_get(sj[F], ks))
        soft = dict(
            n_pairs=[sj[F]["c1"]["n_pairs"] for F in FS],
            excl_fof_median=stats([_get(sj[F], ("c1", "excl_over_fof", "ratio")) for F in FS]),
            excl_fof_mean=stats([_get(sj[F], ("c1", "excl_over_fof", "gmean")) for F in FS]),
            p_sub=stats([_get(sj[F], ("c1", "excl_over_fof", "p_sub")) for F in FS]),
            d15_median=stats([_get(sj[F], ("c2", "depth_R15", "ratio")) for F in FS]),
            d15_mean=stats([_get(sj[F], ("c2", "depth_R15", "gmean")) for F in FS]),
            m200c_fof_median=stats([_get(sj[F], ("c1", "m200c_over_fof", "ratio")) for F in FS]),
            fsub_cdm_mu005_mean=stats([_get(sj[F], ("c2", "fsub_window", "mu_0.05", "fsub_cdm_mean")) for F in FS]),
            fsub_cdm_mu0005_mean=stats([_get(sj[F], ("c2", "fsub_window", "mu_0.005", "fsub_cdm_mean")) for F in FS]),
        )
        seed = dict(
            excl_fof_median=stats(seed_c1(m, "excl_over_fof", "ratio")),
            excl_fof_mean=stats(seed_c1(m, "excl_over_fof", "gmean")),
            p_sub=stats(seed_c1(m, "excl_over_fof", "p_sub")),
            d15_median=stats(seed_c2(m, "ratio")),
            d15_mean=stats(seed_c2(m, "gmean")),
            m200c_fof_median=stats(seed_c1(m, "m200c_over_fof", "ratio")),
            fsub_cdm_mu005_mean=stats(seed_fsub(m, 0.05)),
            fsub_cdm_mu0005_mean=stats(seed_fsub(m, 0.005)),
        )
        ratio = {k: soft[k]["sd"] / seed[k]["sd"] if seed[k]["sd"] else None for k in seed}
        # F = 30 run vs production seed-42 entry (should be identical: F = 30 is production)
        f30 = {k: soft[k]["values"][FS.index(30)] for k in seed}
        s42 = {k: seed[k]["values"][0] for k in seed}
        # z-score of each F value against the seed distribution
        z = {k: [(x - seed[k]["mean"]) / seed[k]["sd"] if seed[k]["sd"] else None for x in soft[k]["values"]] for k in seed}
        out[str(m)] = dict(softening=soft, seeds=seed, sd_soft_over_sd_seed=ratio, F30_values=f30, seed42_production=s42,
                           z_soft_vs_seed_distribution=z)
        print(f"M_hm {m}: pairs {soft['n_pairs']}")
        for k in seed:
            print(f"  {k:22s} soft {['%.4f' % x for x in soft[k]['values']]} sd {soft[k]['sd']:.4f} | seeds {['%.4f' % x for x in seed[k]['values']]}"
                  f" mean {seed[k]['mean']:.4f} sd {seed[k]['sd']:.4f} | ratio {ratio[k]:.2f}")
    json.dump(out, open(os.path.join(a.out, "softening_vs_seed.json"), "w"), indent=1)


def _get(d, ks):
    for k in ks:
        if d is None:
            return None
        d = d.get(k)
    return d


if __name__ == "__main__":
    main()

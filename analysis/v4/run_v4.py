#!/usr/bin/env python
"""Regenerate every table and figure of the v4 results from the run directories.

    python analysis/v4/run_v4.py --seed 20261129

Inputs (read-only; defaults are the locations used for the paper):
    --exp    D:\\cosmo-runs\\experiments\\exp-v4          cdm + six WDM models, 6144^2, seed 1
    --seeds  D:\\cosmo-runs\\experiments\\exp-v4-seeds    seed<N>\\{cdm, two WDM models}, 3072^2
    --conv   D:\\cosmo-runs\\experiments\\conv-20261021   convergence variants (cdm + M_hm = 3000)
    --legacy NAME=DIR (repeatable)                     further experiment directories (v3 data)
Outputs (default <exp>\\analysis_v4): results_v4.json, figures_v4.json and CSV tables.
Model directories are discovered through their meta.json; a model is used only if it has
COMPLETE, PRUNED.txt and the subhalos\\ catalogues (override with --no-flags).
"""
import argparse, datetime, json, math, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from v4lib import core, io, outputs, refs3d
from v4lib import experiment as ex

CONV_VARIANTS = ("control", "np3072", "eps2x", "eta_half", "mesh2048", "seed2")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def upturn_resolution(res):
    """Compare upturn masses of 3072^2 runs with 6144^2 runs of the same k_hm (same M_hm in mass
    units).  Prediction of the transcription (M_lim proportional to d / k_peak): the upturn mass
    doubles when the particle spacing doubles (so the particle NUMBER halves)."""
    rows = []
    full = []   # (source, model result)
    for src, e in (("main", res.get("main", {})), ("conv:control", res.get("convergence", {}).get("variants", {}).get("control", {}))):
        for k, m in e.get("models", {}).items():
            full.append((src, m))

    def partner(m, prefer):
        c = [(s, f) for s, f in full if f["lattice"] > m["lattice"] and abs(f["M_hm_mass"] / m["M_hm_mass"] - 1) < 0.02]
        c.sort(key=lambda t: t[0] != prefer)
        return c[0] if c else (None, None)

    for which in ex.UPTURN_KEYS:
        # seeds suite: mean over seeds
        sd = res.get("seeds", {})
        for k, d in sd.get("scatter", {}).items():
            v = d.get("upturn|" + which)
            any_m = next((r["models"][k] for r in sd["per_seed"].values() if k in r.get("models", {})), None)
            if not v or any_m is None:
                continue
            src, f = partner(any_m, "main")
            rows.append(_row(which, f"seeds mean of {v['n_finite']}/{v['n_seeds']}", any_m, v.get("mean"), v.get("sem"), src, f, v.get("sd")))
        m = res.get("convergence", {}).get("variants", {}).get("np3072", {}).get("models", {})
        for k, mm in m.items():
            src, f = partner(mm, "conv:control")
            u = mm["upturn"][which]
            err = 0.5 * (u["hi"] - u["lo"]) if u.get("hi") and u.get("lo") else None
            rows.append(_row(which, "conv:np3072 (seed 1)", mm, u["best"], err, src, f, None))
    return dict(prediction="M_min(3072^2) / M_min(6144^2) = 2 in mass, 0.5 in particle number (M_lim proportional to d / k_peak)", rows=rows)


def _row(which, source, m, val, err, fsrc, f, sd):
    scale = None
    r = dict(curve=which, source=source, M_hm_particles_coarse=m["M_hm"], k_peak=m["upturn"]["k_peak"], coarse_particles=val, coarse_err=err, coarse_seed_sd=sd,
             m_lim_coarse_particles=m["upturn"]["m_lim_particles"], full_source=fsrc)
    if f is not None:
        scale = (f["lattice"] / m["lattice"]) ** 2
        fu = f["upturn"][which]
        r.update(full_particles=fu["best"], full_lo=fu.get("lo"), full_hi=fu.get("hi"), full_status=fu.get("status"), m_lim_full_particles=f["upturn"]["m_lim_particles"])
        if val and fu["best"]:
            r["mass_ratio_coarse_over_full"] = val * scale / fu["best"]
            ef = 0.5 * (fu["hi"] - fu["lo"]) / fu["best"] if fu.get("hi") and fu.get("lo") else 0.0
            ec = (err / val) if err else 0.0
            r["mass_ratio_err"] = r["mass_ratio_coarse_over_full"] * math.hypot(ef, ec)
            r["predicted_mass_ratio"] = 2.0
    r["coarse_in_base_particles"] = val * (scale or 4.0) if val else None
    r["coarse_err_in_base_particles"] = err * (scale or 4.0) if err else None
    return r


SYS_VARIANTS = {"bins_0.10dex": dict(dex=0.10), "bins_0.20dex": dict(dex=0.20), "m_complete_320": dict(m_complete=320.0), "m_complete_640": dict(m_complete=640.0)}


def systematics(exp_dir, cfg, cache, flags, base):
    """Analysis-choice systematics of the quantiles of the main suite: bin width and completeness
    limit.  Point estimates only (the statistical intervals are those of the fiducial analysis).
    Returns {variant: {M_hm: {sample: {definition: {M20, M50, M80}}}}} and, per quantile, the
    fiducial value with the full range over the variants."""
    out = dict(variants={k: v for k, v in SYS_VARIANTS.items()}, values={}, range={})
    for name, kw in SYS_VARIANTS.items():
        c = core.Config(**{**{k: getattr(cfg, k) for k in ("seed",)}, **kw, "n_boot": 2, "n_boot_fit": 0, "do_fit": False})
        log("systematics variant", name)
        r = ex.analyse_experiment(exp_dir, c, cache, flags, lambda *a: None)
        out["values"][name] = {k: {s: {d: {lev: q[lev]["best"] for lev in ("M20", "M50", "M80")} for d, q in defs.items()} for s, defs in m["quantiles"].items()}
                               for k, m in r["models"].items()}
    for k, m in base["models"].items():
        for s, defs in m["quantiles"].items():
            for d, q in defs.items():
                for lev in ("M20", "M50", "M80"):
                    fid = q[lev]["best"]
                    alt = {n: out["values"][n].get(k, {}).get(s, {}).get(d, {}).get(lev) for n in SYS_VARIANTS}
                    vals = [v for v in [fid] + list(alt.values()) if v is not None]
                    out["range"].setdefault(k, {}).setdefault(s, {}).setdefault(d, {})[lev] = dict(
                        fiducial=fid, min=min(vals) if vals else None, max=max(vals) if vals else None, n_variants_bracketed=sum(v is not None for v in alt.values()), **alt)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default=r"D:\cosmo-runs\experiments\exp-v4")
    ap.add_argument("--seeds", default=r"D:\cosmo-runs\experiments\exp-v4-seeds")
    ap.add_argument("--conv", default=r"D:\cosmo-runs\experiments\conv-20261021")
    ap.add_argument("--legacy", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache", default=None, help="directory for parsed-catalogue .npz files (default <out>/cache)")
    ap.add_argument("--seed", type=int, default=20261129, help="seed of every bootstrap")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-fit", type=int, default=100)
    ap.add_argument("--no-flags", action="store_true", help="do not require COMPLETE and PRUNED.txt")
    ap.add_argument("--skip", default="", help="comma list of: main,systematics,seeds,conv")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.exp, "analysis_v4")
    os.makedirs(out, exist_ok=True)
    cache = a.cache or os.path.join(out, "cache")
    skip = set(a.skip.split(",")) if a.skip else set()
    flags = not a.no_flags
    cfg = core.Config(seed=a.seed, n_boot=a.n_boot, n_boot_fit=a.n_boot_fit)
    cfg_light = core.Config(seed=a.seed, n_boot=a.n_boot, n_boot_fit=0)
    res = dict(meta=dict(created=datetime.datetime.now().isoformat(timespec="seconds"), command=" ".join([os.path.basename(sys.executable)] + sys.argv),
                         code="analysis/v4 (run_v4.py, v4lib/)", numpy=np.__version__, python=sys.version.split()[0],
                         config=cfg.as_dict(), inputs=dict(exp=a.exp, seeds=a.seeds, conv=a.conv, legacy=a.legacy),
                         units="masses in particle masses of each run unless stated; x = M/M_hm; R/R_hm = (M/M_hm)^(1/2)",
                         definitions=core.__doc__, inclusive_mass=__import__("v4lib.inclusive", fromlist=["x"]).__doc__),
               refs3d=refs3d.table())
    priv = {}
    if "main" not in skip:
        log("main suite", a.exp)
        priv["main"] = ex.analyse_experiment(a.exp, cfg, cache, flags, log)
        log("  status:", priv["main"].get("status"), "models:", list(priv["main"]["models"]), "pending:", priv["main"]["pending"])
        if priv["main"].get("models") and "systematics" not in skip:
            priv["systematics"] = systematics(a.exp, cfg, cache, flags, priv["main"])
    priv["legacy"] = {}
    for item in a.legacy:
        name, d = item.split("=", 1)
        log("legacy suite", name, d)
        priv["legacy"][name] = ex.analyse_experiment(d, cfg, cache, False, log)
    if "seeds" not in skip and os.path.isdir(a.seeds):
        per = {}
        for name in sorted(os.listdir(a.seeds), key=lambda t: (len(t), t)):
            d = os.path.join(a.seeds, name)
            if os.path.isdir(d) and name.lower().startswith("seed"):
                log("seed suite", name)
                r = ex.analyse_experiment(d, cfg_light, cache, flags, log)
                if r.get("models"):
                    per[name] = r
                else:
                    log("   skipped:", r.get("status"), "pending:", r.get("pending"))
        priv["seeds"] = dict(dir=a.seeds, per_seed=per, n_seeds=len(per), scatter=ex.seed_scatter(per), universality_summed=ex.universality_summed(per))
        s1 = {}
        for k in priv["seeds"]["scatter"]:
            cm = next((r["models"][k] for r in per.values() if k in r["models"]), None)
            for mk, mm in priv.get("main", {}).get("models", {}).items():
                if cm and abs(mm["M_hm_mass"] / cm["M_hm_mass"] - 1) < 0.02:
                    s1[k] = dict(ex.scalars(mm), _note=f"main-suite model M_hm = {mk} particles at {mm['lattice']}^2; completeness {mm['m_complete']:g} of its own particles")
        priv["seeds"]["seed1_full_resolution"] = s1
    if "conv" not in skip and os.path.isdir(a.conv):
        var = {}
        for name in CONV_VARIANTS:
            d = os.path.join(a.conv, name)
            if os.path.isdir(d):
                log("convergence variant", name)
                var[name] = ex.analyse_experiment(d, cfg_light, cache, False, log, only_mhm=None)
        priv["convergence"] = dict(dir=a.conv, variants=var, sensitivity=ex.convergence(var))
    priv["upturn_resolution"] = upturn_resolution(priv)
    res.update(ex.strip(priv))
    res["headline"] = outputs.headline(res)
    src = "analysis/v4/run_v4.py --seed %d" % a.seed
    figs = dict(paper="How the mass definition shapes warm-dark-matter subhalo suppression: lessons from a two-dimensional GPU testbed",
                note=f"v4. Every series is computed by {src} from the run directories listed in results_v4.json (meta.inputs).",
                figures=outputs.figures(res, src))
    outputs.write_tables(res, out)
    with open(os.path.join(out, "results_v4.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, allow_nan=False, default=_default)
    with open(os.path.join(out, "figures_v4.json"), "w", encoding="utf-8") as f:
        json.dump(figs, f, indent=1, allow_nan=False, default=_default)
    log("written", out)
    return res


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
r"""v5.1 analysis driver (tables C1-C7), read-only on every run directory. Same structure as
analysis/v5/run_v5.py; v5.1 changes: bootstrap keyed on the sample (identical samples give
identical intervals in every table), mean of ln r with intervals and the hurdle split, cluster-level
tests, linear seed mean/sd, pre-infall satellite window and quantities, pooled C4 and satellite rows,
universality with 0.5 <= M/M_hm <= 10. Extra re-analyses (E1-E8) are in extras_v51.py.

    python -I analysis/v51/run_v51.py [--out C:\cosmo-runs\analysis_v51] [--work D:\cosmo-runs\analysis_v5_work]
                                    [--quick] [--skip 2d,seeds,rerun,v5_2d,3d,v3d]

Inputs (defaults):
  2D seed 1, 6144^2      D:\cosmo-runs\experiments\exp-v4\<model>
  2D seeds 2-11, 3072^2  D:\cosmo-runs\experiments\exp-v4-seeds\seed<N>\<model>
  2D a = 1 re-runs       <work>\rerun2d\<variant>\<model>   (rerun_subfind_a1.py)
  2D v5 runs             C:\cosmo-runs\exp-v5-2d\<variant>\<model>
  3D runs                C:\cosmo-runs\exp-3d\<run>\finder
Outputs: results_v5.json, summary_v5.txt and CSV tables in --out. Per-pair results are cached in
<work>\pair_cache (keyed by the catalogue files' mtimes) so that re-running after new runs appear
only analyses the new pairs.
"""
import argparse, csv, datetime, glob, hashlib, json, math, os, pickle, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from v51lib import d2, d3, estimators as es, lit, load2d, report  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "v3d"))
from v3dlib import io as io3  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ----------------------------------------------------------------------------- run discovery
def models_2d(d):
    """(cdm dir, {M_hm: dir}) for complete 2D model dirs under d (needs subhalos/branches + tree)."""
    cdm, wdm = None, {}
    if not os.path.isdir(d):
        return None, {}
    for name in sorted(os.listdir(d)):
        md = os.path.join(d, name)
        need = [os.path.join(md, "meta.json")] + [os.path.join(md, "subhalos", f) for f in ("subfind_meta.json", "branches_a1.000.csv", "hosts_a1.000.csv", "tree.csv")]
        if not all(os.path.isfile(p) for p in need):
            continue
        with open(os.path.join(md, "meta.json"), encoding="utf-8-sig") as f:
            m = json.load(f)
        dm = m.get("dm") or {}
        if dm.get("model", "cdm") == "cdm":
            cdm = md
        else:
            wdm[float(dm["M_hm_particles"])] = md
    return cdm, dict(sorted(wdm.items()))


def key_dirs(*dirs):
    h = hashlib.sha1()
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "subhalos", "*a1.000*.csv")) + glob.glob(os.path.join(d, "finder", "branches.csv")) +
                        glob.glob(os.path.join(d, "finder", "catalogs", "groups_*.csv"))):
            st = os.stat(f)
            h.update(f"{f}|{st.st_mtime_ns}|{st.st_size}".encode())
    return h.hexdigest()[:20]


class PairCache:
    def __init__(self, d, version="v51r1"):
        self.d = d; self.v = version
        os.makedirs(d, exist_ok=True)

    def get(self, tag, key, fn):
        p = os.path.join(self.d, hashlib.sha1(f"{tag}|{key}|{self.v}".encode()).hexdigest()[:20] + ".pkl")
        if os.path.isfile(p):
            with open(p, "rb") as f:
                return pickle.load(f)
        r = fn()
        with open(p, "wb") as f:
            pickle.dump(r, f)
        return r


# ----------------------------------------------------------------------------- 2D
def analyse_suite_2d(exp, label, cfg, cache, pc, full=True, curves=True):
    """Every WDM model of a 2D suite against its CDM run."""
    cdm, wdm = models_2d(exp)
    out = dict(dir=exp, label=label, models={})
    if cdm is None or not wdm:
        out["status"] = "no complete cdm + wdm pair"
        return out
    C = None
    for mhm, wd in wdm.items():
        key = key_dirs(cdm, wd)

        def work():
            nonlocal C
            if C is None:
                C = load2d.load_model(cdm, cache)
            W = load2d.load_model(wd, cache)
            P = d2.prepare(C, W, cfg)
            r = dict(M_hm=mhm, lattice=W.lattice, seed=W.seed, particle_mass=W.mp, dir_cdm=cdm, dir_wdm=wd,
                     frac_groups_without_bound_central=dict(cdm=float((C.h_central < 0).mean()), wdm=float((W.h_central < 0).mean())))
            r["c1"] = d2.field_double_ratios(P, cfg, label)
            r["c2"] = d2.depth_tests(P, cfg, label)
            if full:
                r["c3"] = d2.sub_decomposition(C, W, cfg, label)
            if curves:
                r["_curves"] = dict(field=d2.curves_field(P, cfg), sub_all=d2.curves_sub(C, W, P, cfg))
            return r
        out["models"][f"{mhm:g}"] = pc.get(f"2d|{label}|{full}|{curves}", key, work)
        log(f"  2D {label} M_hm={mhm:g} done")
    out["status"] = "ok"
    return out


def universality_block(suite, cfg):
    """C5 on one suite: GLS collapse/drift and M50 drift for field and sub_all definitions."""
    res = {}
    for samp, defs in (("field", ("fof", "excl", "incl", "excl_partner", "fof_partner")), ("sub_all", ("excl", "incl", "excl_partner", "incl_partner"))):
        for d in defs:
            cb = {k: m["_curves"][samp][d] for k, m in suite["models"].items() if "_curves" in m and d in m["_curves"].get(samp, {})}
            if len(cb) < 2:
                continue
            for tag, xm, xl in (("x_le_10", 10.0, 0.0), ("x_le_30", 30.0, 0.0), ("x_0p5_to_10", 10.0, 0.5)):
                res.setdefault(samp, {}).setdefault(d, {})[tag] = d2.universality_tests(cb, cfg, xm, xl)
    # Holm over the drift tests (x <= 10, GLS z) and collapse tests
    flat = [(s, d) for s in res for d in res[s]]
    for kind, getp in (("drift", lambda u: (u.get("drift") or {}).get("z")), ("collapse", lambda u: (u.get("collapse") or {}).get("p"))):
        ps = []
        for s, d in flat:
            u = res[s][d]["x_le_10"]
            if kind == "drift":
                z = getp(u)
                ps.append(2 * es.norm_sf(abs(z)) if z is not None else None)
            else:
                ps.append(getp(u))
        adj = es.holm(ps)
        for (s, d), p, a in zip(flat, ps, adj):
            res[s][d]["x_le_10"][f"{kind}_p_raw"] = p
            res[s][d]["x_le_10"][f"{kind}_p_holm"] = a
    return res


def seed_trends(seed_suites):
    """Paired across-seed drift tests: per seed, the difference (M_hm 750 - 250 own particles) of
    the field ratio curves (mean over shared bins x <= 10) and of ln M50; t test over seeds."""
    out = {}
    for samp, defs in (("field", ("fof", "excl", "incl", "excl_partner")), ("sub_all", ("excl", "incl", "excl_partner"))):
        for d in defs:
            diff, diff05, dm50, bsd = {}, {}, {}, []
            for lab, s in seed_suites.items():
                ks = sorted(s["models"], key=float)
                if len(ks) < 2:
                    continue
                a, b = s["models"][ks[0]]["_curves"][samp][d], s["models"][ks[-1]]["_curves"][samp][d]
                use = a["valid"] & b["valid"] & (a["n_cdm"] >= 20) & (b["n_cdm"] >= 20) & (a["x"] <= 10.0001) & np.isfinite(a["y"]) & np.isfinite(b["y"])
                if use.sum():
                    diff[lab] = float(np.mean(b["y"][use] - a["y"][use]))
                u05 = use & (a["x"] >= 0.5 * 0.9999)
                if u05.sum():
                    diff05[lab] = float(np.mean(b["y"][u05] - a["y"][u05]))
                    bsd.append(float(np.nanstd(np.nanmean(b["yb"][:, use] - a["yb"][:, use], 1), ddof=1)))
                qa, qb = a["M50"], b["M50"]
                if es.gate_quantile(qa)[0] and es.gate_quantile(qb)[0]:
                    dm50[lab] = math.log(qb["best"] / qa["best"])
            out.setdefault(samp, {})[d] = dict(curve_diff_heavy_minus_light=es.seed_trend(diff), curve_diff_heavy_minus_light_x_ge_0p5=es.seed_trend(diff05),
                                                dlnM50_heavy_minus_light=es.seed_trend(dm50),
                                                n_seeds_with_both_M50_publishable=len(dm50),
                                                calibration=dict(across_seed_sd=float(np.std(list(diff.values()), ddof=1)) if len(diff) > 2 else None,
                                                                 median_within_seed_paired_boot_sd=float(np.median(bsd)) if bsd else None))
    return out


def rerun_block(work, cfg, cache, pc):
    """C2/C3: a = 1 re-runs of the frozen 2D finder with other escape factors and n_min."""
    root = os.path.join(work, "rerun2d")
    out = {}
    if not os.path.isdir(root):
        return out
    for v in sorted(os.listdir(root)):
        vd = os.path.join(root, v)
        if not os.path.isdir(vd):
            continue
        cdm, wdm = models_2d(vd)
        if cdm is None:
            continue
        res = {}
        for mhm, wd in wdm.items():
            key = key_dirs(cdm, wd)

            def work_():
                C = load2d.load_model(cdm, cache); W = load2d.load_model(wd, cache)
                P = d2.prepare(C, W, cfg)
                r = dict(frac_groups_without_bound_central=dict(cdm=float((C.h_central < 0).mean()), wdm=float((W.h_central < 0).mean())))
                big_c, big_w = C.h_nfof >= cfg.m_complete, W.h_nfof >= cfg.m_complete
                r["frac_without_bound_central_ge_complete"] = dict(cdm=float((C.h_central[big_c] < 0).mean()), wdm=float((W.h_central[big_w] < 0).mean()))
                r["c1"] = d2.field_double_ratios(P, cfg, "rerun_" + v)
                r["c2_native_and_depth"] = {k: x for k, x in d2.depth_tests(P, cfg, "rerun_" + v).items() if k in ("native_nmin20", "depth_R15", "nthr_50", "nthr_100", "fsub_window")}
                # matched counted satellites at a = 1 (no peak available in a one-snapshot run)
                iw, ip, uw, meth = d2.sub_pairs(C, W, cfg)
                g = np.sqrt(W.b_ma1[iw] * C.b_ma1[ip])
                k = (g >= max(cfg.window[0] * mhm, cfg.m_complete)) & (g < cfg.window[1] * mhm)
                rng = d2.st4.rng_for(cfg.seed, f"rerun_sub|{v}|{mhm:g}")
                r["sub_a1_shift"] = es.shift(W.b_ma1[iw][k], C.b_ma1[ip][k], rng, cfg.n_boot, uw[k])
                # bound fraction of matched satellites at a = 1 relative to production is in summary
                return r
            res[f"{mhm:g}"] = pc.get(f"rerun|{v}", key, work_)
        out[v] = res
        log(f"  rerun {v}: {list(res)}")
    return out


# ----------------------------------------------------------------------------- 3D
def binary_tag(name):
    """v4-era 3D runs (cdm, wdm300, ..., *_n256) vs v5-binary runs (named *_s<seed>, *_L40...; RUNS_v5.md)."""
    import re
    return "v5" if re.search(r"_s\d+|_L\d+|_v5$", name) else "v4"


def discover_3d(root):
    runs = io3.discover(root)
    suites = {}
    for name, f in runs.items():
        try:
            with open(glob.glob(os.path.join(f, "catalogs", "cat_a*.json"))[-1], encoding="utf-8") as fh:
                m = json.load(fh)
        except (IndexError, OSError, ValueError):
            continue
        key = (int(m["seed"]), int(m["n_side"]), round(float(m["box"]), 6), binary_tag(name))
        suites.setdefault(key, []).append((name, f, float(m["M_hm_particles"] or 0)))
    return suites


def analyse_3d(root, cfg, pc, do_c4=True):
    out = {}
    pos_cache = {}
    for key, runs in sorted(discover_3d(root).items()):
        cdm = [r for r in runs if r[2] == 0]
        if len(cdm) != 1:
            continue
        cname, cf, _ = cdm[0]
        label = f"seed{key[0]}_n{key[1]}_L{key[2]:g}_{key[3]}"
        s = dict(cdm=cname, seed=key[0], n_side=key[1], box=key[2], binary=key[3], models={})
        C = None
        for wname, wf, mhm in sorted((r for r in runs if r[2] > 0), key=lambda r: r[2]):
            k = key_dirs(os.path.dirname(cf), os.path.dirname(wf))

            def work():
                nonlocal C
                if C is None:
                    C = io3.load(cf, cname)
                W = io3.load(wf, wname)
                if abs(W.a - C.a) > 1e-3:
                    return dict(status=f"final a differs ({W.a} vs {C.a})")
                P = d3.prepare(C, W, cfg)
                r = dict(run_wdm=wname, M_hm=mhm, M_hm_ref128=mhm / ((W.n_side / 128.0) ** 3 * (20.0 / W.box) ** 3), match_info=P["match_info"],
                         frac_groups_without_central=dict(cdm=float((C.h_central < 0).mean()), wdm=float((W.h_central < 0).mean())))
                r["c1"] = d3.field_double_ratios(P, cfg, label)
                r["c2"] = d3.depth_tests(P, cfg, label)
                r["sub"] = d3.sub_same_objects(C, W, cfg, label)
                if do_c4 and os.path.isfile(os.path.join(os.path.dirname(cf), "snap_a1.0000.bin")) and os.path.isfile(os.path.join(os.path.dirname(wf), "snap_a1.0000.bin")):
                    r["c4"] = d3.m200c_diagnostics(P, cfg, os.path.dirname(cf), os.path.dirname(wf), pos_cache, label)
                else:
                    r["c4"] = dict(status="a = 1 snapshot not kept")
                return r
            try:
                s["models"][f"{mhm:g}"] = pc.get(f"3d3|{label}", k, work)
            except Exception as e:   # report and continue
                s["models"][f"{mhm:g}"] = dict(status=f"error: {e.__class__.__name__}: {e}")
            log(f"  3D {label} {wname} done")
        pos_cache.clear()
        out[label] = s
    return out


SEED_QTY = [("c1", "excl_over_fof"), ("c1", "incl_over_fof"), ("c1", "m200c_over_fof"), ("c1", "m200m_over_fof"), ("c1", "m200c_over_m200m"),
            ("c1", "shift_fof"), ("c1", "shift_excl"), ("c1", "shift_m200c"), ("c2", "depth_R15"), ("c2", "nthr_50"), ("c4", "shift_c_nfw_rhalf"),
            ("c4", "nfw_predicted_m200c_over_m200m_double_ratio"), ("c4", "measured_m200c_over_m200m_double_ratio"), ("c4", "shift_c_nfw_vmax"),
            ("sub", "excl_over_fof_pre"), ("sub", "wholewin:excl_over_fof_pre"), ("sub", "excl_pre_over_fof_pre"), ("sub", "excl_pre_over_incl_pre"),
            ("sub", "excl_a1_over_excl_pre"), ("sub", "shift_excl_a1"), ("sub", "shift_fof_pre"), ("sub", "shift_excl_pre")]


def seed_aggregate_3d(res3d, v3d=None):
    """Mean +- seed scatter over seeds of each (n_side, box, M_hm), L20 and L40 kept apart."""
    groups = {}
    for lab, s in res3d.items():
        for m, r in s["models"].items():
            groups.setdefault((s["n_side"], s["box"], m, s.get("binary", "v4")), {})[s["seed"]] = r
    out = {}
    for (n, box, m, binv), by_seed in sorted(groups.items(), key=lambda t: (t[0][3], t[0][1], t[0][0], float(t[0][2]))):
        e = dict(n_side=n, box=box, M_hm=m, binary=binv, seeds=sorted(by_seed), n_seeds=len(by_seed), quantities={})
        for blk, q in SEED_QTY:
            vals = {}
            for sd, r in by_seed.items():
                x = (r.get(blk) or {}).get(q) or {}
                if x.get("ratio") is not None:
                    vals[sd] = (x["ratio"], x.get("n"), x.get("lo"), x.get("hi"))
            v = np.array([t[0] for t in vals.values()])
            d = dict(n_seeds=len(v), per_seed={str(k): dict(value=t[0], n=t[1], lo=t[2], hi=t[3]) for k, t in vals.items()})
            if len(v) >= 2:
                d.update(mean=float(v.mean()), sd=float(v.std(ddof=1)), sem=float(v.std(ddof=1) / math.sqrt(len(v))),
                         mean_ln=float(np.exp(np.log(v).mean())), n_objects_total=int(sum((t[1] or 0) for t in vals.values())))
            elif len(v) == 1:
                d.update(mean=float(v[0]), sd=None, note="single seed: no seed scatter")
            e["quantities"][f"{blk}.{q}"] = d
        if v3d:
            e["v3d"] = report.v3d_seed_quantities(v3d, n, box, m, by_seed, binv)
        out[f"{binv}_n{n}_L{box:g}_M{m}"] = e
    return out


COMB_Q = ["excl_over_fof", "incl_over_fof", "m200c_over_fof", "m200m_over_fof", "m200c_over_m200m", "shift_fof", "shift_excl", "shift_m200c"]
COMB_DEPTH = ["native_nmin20", "depth_R15", "depth_R12.5", "depth_R5", "depth_R50", "nthr_50"]
COMB_SUB = ["excl_over_fof_pre", "excl_pre_over_fof_pre", "excl_pre_over_incl_pre", "incl_pre_over_fof_pre", "excl_a1_over_excl_pre",
            "shift_excl", "shift_excl_pre", "shift_incl_pre", "shift_fof_pre", "shift_excl_a1"]
COMB_C4 = ["shift_c_nfw_rhalf", "shift_c_nfw_vmax", "nfw_predicted_m200c_over_m200m_double_ratio", "measured_m200c_over_m200m_double_ratio"]


def seed_combined_3d(res3d, n_boot=2000, seed=20261129):
    """C1/C2/C4 3D headline: v5-binary runs only. Rows: 128^3/L20 combined over seeds (hierarchical
    seed + block bootstrap), 256^3/L40 (own row), 256^3/L20 resolution pair (own row)."""
    from v4lib import stats as st4
    groups = {}
    for lab, s in res3d.items():
        if s.get("binary") != "v5":
            continue
        for m, r in s["models"].items():
            if "c1" in r:
                groups.setdefault((s["n_side"], s["box"], m), []).append((s["seed"], r))
    out = {}
    for (n, box, m), lst in sorted(groups.items(), key=lambda t: (t[0][1], t[0][0], float(t[0][2]))):
        lst = sorted(lst, key=lambda t: t[0])
        row = dict(n_side=n, box=box, M_hm=m, M_hm_ref128=lst[0][1].get("M_hm_ref128"), seeds=[sd for sd, _ in lst],
                   label=("128^3/L20 seeds combined" if (n == 128 and abs(box - 20) < 1e-6) else f"{n}^3/L{box:g}"), q={})
        rng = st4.rng_for(seed, f"comb|{n}|{box}|{m}")
        for q in COMB_Q:
            g = [(r["c1"]["_obj"][q], r["c1"]["_obj"]["units"], r["c1"]["_obj"]["sub_excl"] if q == "excl_over_fof" else None) for _, r in lst if "_obj" in r["c1"]]
            row["q"][q] = es.combined_median(g, rng, n_boot)
        for q in COMB_DEPTH:
            g = [(r["c2"][q]["_lr"], r["c2"][q]["_units"], r["c2"][q].get("_sub")) for _, r in lst if "_lr" in (r["c2"].get(q) or {})]
            row["q"]["depth:" + q] = es.combined_median(g, rng, n_boot)
        for q in COMB_SUB:
            for ids_only in (False, True):
                g = []
                for _, r in lst:
                    o = (r.get("sub") or {}).get("_obj")
                    if not o or q not in o:
                        continue
                    k = o["ids"] if ids_only else np.ones(len(o["units"]), bool)
                    sb = o["sub_pre"][k] if q in ("excl_pre_over_incl_pre", "excl_pre_over_fof_pre") else None
                    g.append((o[q][k], o["units"][k], sb))
                if g:
                    row["q"]["sat:" + q + ("_ids_only" if ids_only else "")] = es.combined_median(g, rng, n_boot)
        for q in COMB_C4:
            g = [(r["c4"]["_obj"][q], r["c4"]["_obj"]["units"]) for _, r in lst if "_obj" in (r.get("c4") or {})]
            if g:
                row["q"]["c4:" + q] = es.combined_median(g, rng, n_boot)
        out[f"n{n}_L{box:g}_M{m}"] = row
    return out


# ----------------------------------------------------------------------------- v3d (fixed) and C6
def run_v3d_fixed(root, out_dir, v4json):
    os.makedirs(out_dir, exist_ok=True)
    cmd = [sys.executable, "-I", os.path.join(HERE, "..", "v3d", "run_v3d.py"), "--root", root, "--out", out_dir, "--v4", v4json, "--n-boot-fit", "50"]
    with open(os.path.join(out_dir, "run_v3d.log"), "w") as lo:
        r = subprocess.run(cmd, stdout=lo, stderr=subprocess.STDOUT)
    p = os.path.join(out_dir, "results_3d.json")
    if r.returncode != 0 or not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def c6_fix_existing(src, dst):
    """Corrected copy of the archived v4-era results_3d.json: every parametric-fit R50 recomputed
    as M50^(1/3) (was M50^(1/2)); returns the list of changes."""
    with open(src, encoding="utf-8") as f:
        r = json.load(f)
    changes = []
    for lab, s in r.get("suites", {}).items():
        for m, mr in s.get("models", {}).items():
            for samp, defs in mr.get("fit", {}).items():
                for d, fr in defs.items():
                    if fr.get("status") == "ok" and fr.get("M50"):
                        old = fr.get("R50")
                        fr["R50"] = fr["M50"] ** (1 / 3)
                        fr["R50_v4_buggy_sqrt"] = old
                        changes.append(dict(suite=lab, M_hm=m, sample=samp, definition=d, M50=fr["M50"], R50_old=old, R50_new=fr["R50"],
                                            old_was_sqrt=bool(old is not None and abs(old - math.sqrt(fr["M50"])) < 1e-9 * max(1, old))))
    r.setdefault("meta", {})["v5_C6_fix"] = "fit R50 recomputed as M50^(1/3) (was M50^(1/2)); see analysis/v3d/v3dlib/core.py fix_fit_radius_3d"
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1)
    return changes


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v51")
    ap.add_argument("--work", default=r"D:\cosmo-runs\analysis_v5_work")
    ap.add_argument("--exp", default=r"D:\cosmo-runs\experiments\exp-v4")
    ap.add_argument("--seeds", default=r"D:\cosmo-runs\experiments\exp-v4-seeds")
    ap.add_argument("--v5-2d", default=r"C:\cosmo-runs\exp-v5-2d")
    ap.add_argument("--root3d", default=r"C:\cosmo-runs\exp-3d")
    ap.add_argument("--skip", default="")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    skip = set(x for x in a.skip.split(",") if x)
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.work, "cache")
    pc = PairCache(os.path.join(a.work, "pair_cache"))
    cfg2, cfg3 = d2.Cfg(n_boot=a.n_boot), d3.Cfg(n_boot=a.n_boot)
    R = dict(meta=dict(created=datetime.datetime.now().isoformat(timespec="seconds"), argv=sys.argv, config_2d={k: getattr(cfg2, k) for k in dir(d2.Cfg) if not k.startswith("_") and not callable(getattr(cfg2, k))},
                       config_3d={k: getattr(cfg3, k) for k in dir(d3.Cfg) if not k.startswith("_") and not callable(getattr(cfg3, k))},
                       min_n=es.MIN_N, min_frac_bracketed=es.MIN_FRAC_BRACKETED,
                       pair_rule="FoF-window central pairs: WDM bound central tracer-matched to a CDM branch that is the bound central of its group at a = 1; "
                                 "both exclusive masses > 0; sqrt(N_FoF,W N_FoF,C) in [max(1.06 M_hm, 160 m_p), 6.67 M_hm). Identical in 2D and 3D.",
                       bootstrap="paired: a pair is resampled as a whole; object bootstrap and block bootstrap (10x10 patches 2D, 4^3 sub-cubes 3D, block of the CDM group); "
                                 "intervals = the wider of the two 16-84 per cent percentile intervals"))
    if "2d" not in skip:
        log("2D seed 1, 6144^2")
        R["seed1_6144"] = analyse_suite_2d(a.exp, "seed1_6144", cfg2, cache, pc)
        R["c5_universality_seed1"] = universality_block(R["seed1_6144"], cfg2)
    if "seeds" not in skip:
        R["seeds_3072"] = {}
        for sd in sorted(glob.glob(os.path.join(a.seeds, "seed*")), key=lambda p: int(os.path.basename(p)[4:])):
            lab = os.path.basename(sd)
            R["seeds_3072"][lab] = analyse_suite_2d(sd, lab + "_3072", cfg2, cache, pc, full=True)
        R["c5_seed_trends_3072"] = seed_trends(R["seeds_3072"])
    if "rerun" not in skip:
        log("2D a = 1 re-runs")
        R["reruns_a1"] = rerun_block(a.work, cfg2, cache, pc)
    if "v5_2d" not in skip:
        log("2D v5 runs")
        R["v5_2d"] = {}
        if os.path.isdir(a.v5_2d):
            for vd in sorted(glob.glob(os.path.join(a.v5_2d, "*"))):
                if os.path.isdir(vd) and os.path.basename(vd) not in ("runner_logs",):
                    cdm, wdm = models_2d(vd)
                    if cdm and wdm:
                        R["v5_2d"][os.path.basename(vd)] = analyse_suite_2d(vd, "v5_" + os.path.basename(vd), cfg2, cache, pc)
                    else:
                        R["v5_2d"][os.path.basename(vd)] = dict(status="incomplete", cdm=bool(cdm), wdm=list(wdm))
    if "3d" not in skip:
        log("3D")
        R["d3"] = analyse_3d(a.root3d, cfg3, pc)
    v3d = None
    if "v3d" not in skip:
        log("v3d (fixed) on all 3D runs")
        v3d = run_v3d_fixed(a.root3d, os.path.join(a.work, "v3d51"), os.path.join(a.exp, "analysis_v4", "results_v4.json"))
        if v3d:
            for f in ("results_3d.json", "summary_3d.txt", "compare_2d_3d.csv", "quantiles.csv", "fits.csv", "window.csv", "per_object.csv"):
                p = os.path.join(a.work, "v3d51", f)
                if os.path.isfile(p):
                    shutil.copy(p, os.path.join(a.out, "v3d_" + f))
    if "d3" in R:
        R["d3_seed_aggregate"] = seed_aggregate_3d(R["d3"], v3d)
        R["d3_v5_combined"] = seed_combined_3d(R["d3"], a.n_boot)
    R["c6"] = dict(changes=c6_fix_existing(r"C:\cosmo-runs\exp-3d\analysis_3d\results_3d.json", os.path.join(a.out, "results_3d_v4era_C6fixed.json")),
                   code_fix="analysis/v3d/v3dlib/core.py: fix_fit_radius_3d() after fit_one (R50 = M50^(1/3)); also L40 host_min and M_hm_ref128 scaling, resolution table keyed by suite")
    R["c5_gated_3d"] = report.gated_3d_rows(v3d) if v3d else []
    R["c7"] = dict(rows=lit.table())
    R["v5_2d_status"] = report.v5_2d_status(a.v5_2d)
    R["v5_3d_status"] = report.v5_3d_status(a.root3d)
    report.write_all(R, a.out)
    log("written", a.out)


if __name__ == "__main__":
    main()

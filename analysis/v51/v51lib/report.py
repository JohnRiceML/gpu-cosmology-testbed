"""Outputs of v5: results_v5.json, CSV tables, summary_v5.txt (see summary.py for the text)."""
import csv, glob, json, math, os
import numpy as np
from . import estimators as es


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def r4(v):
    if v is None or isinstance(v, (str, bool)):
        return v
    try:
        v = float(v)
    except (TypeError, ValueError):
        return v
    return float(f"{v:.5g}") if math.isfinite(v) else None


def wcsv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else r4(v) for v in r])


DR_COLS = ["n", "ratio", "lo", "hi", "lo95", "hi95", "ratio_of_medians", "mean_ln", "frac_gt_1", "sign_test_p", "wilcoxon_p", "n_units", "status",
           # v5.1 additions (appended so that the v5 column positions are unchanged)
           "gmean", "gmean_lo", "gmean_hi", "frac_tie", "p_sub", "p_sub_lo", "p_sub_hi", "cond_mean_ln", "cond_mean_ln_lo", "cond_mean_ln_hi",
           "mean_ln_nosub", "n_clusters", "cluster_sign_p", "cluster_wilcoxon_p", "zero_width"]


def dr_row(x):
    x = x or {}
    return [x.get(c) for c in DR_COLS]


# ----------------------------------------------------------------------------- v3d helpers
def _g(d, *k):
    for kk in k:
        if not isinstance(d, dict) or kk not in d:
            return None
        d = d[kk]
    return d


def gated_3d_rows(v3d):
    """C5 reporting rules applied to the (fixed) v3d results: every per-object shift, window
    ratio and quantile with publish flag and reason (n >= 10, err > 0, bracketing)."""
    rows = []
    for lab, s in v3d.get("suites", {}).items():
        for m, r in s.get("models", {}).items():
            for samp, defs in r.get("per_object", {}).items():
                if samp not in ("field", "sub"):
                    continue
                for d, v in defs.items():
                    if isinstance(v, dict) and "window" in v:
                        w = v["window"]
                        ok, why = es.gate_value(w.get("n"), w.get("err"))
                        rows.append([lab, m, "per_object_shift", samp, d, w.get("median") if ok else None, w.get("lo") if ok else None, w.get("hi") if ok else None, w.get("n"), ok, why])
            for samp, defs in r.get("window", {}).items():
                for d, w in defs.items():
                    n = min(w.get("n_cdm") or 0, w.get("n_wdm") or 0)
                    ok, why = es.gate_value(n, w.get("err"))
                    rows.append([lab, m, "window_count_ratio", samp, d, w.get("ratio") if ok else None, None, None, n, ok, why])
            for samp, defs in r.get("quantiles", {}).items():
                ncdm = None
                for d, q in defs.items():
                    c = _g(r, "curves", samp, d) or {}
                    ncdm = sum(c.get("n_cdm") or [])
                    for lev, x in q.items():
                        ok, why = es.gate_quantile(x, ncdm)
                        rows.append([lab, m, f"quantile_{lev}", samp, d, x.get("best") if ok else None, x.get("lo") if ok else None, x.get("hi") if ok else None, ncdm, ok, why])
    return rows


def v3d_seed_quantities(v3d, n, box, m, by_seed, binv="v4"):
    """Gated v3d M50 / window quantities of one (n_side, box, M_hm, binary) across seeds."""
    out = {}
    suites = {lab: s for lab, s in v3d.get("suites", {}).items() if s.get("n_side") == n and abs(s.get("box", 0) - box) < 1e-6
              and s.get("binary", "v4") == binv}
    for name, path, key, kind in (("M50 field FoF", ("quantiles", "field", "fof", "M50"), "best", "q"), ("M50 field excl", ("quantiles", "field", "excl", "M50"), "best", "q"),
                                  ("M50 field M200c", ("quantiles", "field", "m200c", "M50"), "best", "q"),
                                  ("window field excl own", ("window", "field", "excl"), "ratio", "w"), ("window field excl partner", ("window", "field", "excl_partner"), "ratio", "w"),
                                  ("window field FoF own", ("window", "field", "fof"), "ratio", "w")):
        vals = {}
        for lab, s in suites.items():
            r = s.get("models", {}).get(m)
            if not r:
                continue
            x = _g(r, *path) or {}
            if kind == "q":
                ok, _ = es.gate_quantile(x)
            else:
                ok, _ = es.gate_value(min(x.get("n_cdm") or 0, x.get("n_wdm") or 0), x.get("err"))
            if ok:
                vals[s.get("seed")] = x[key]
        v = np.array(list(vals.values()), float)
        out[name] = dict(n_seeds_publishable=len(v), n_seeds=len(suites), mean=float(v.mean()) if len(v) else None,
                         sd=float(v.std(ddof=1)) if len(v) >= 2 else None, per_seed={str(k): x for k, x in vals.items()})
    return out


# ----------------------------------------------------------------------------- new-run status
def v5_2d_status(root):
    out = dict(root=root, readme=os.path.isfile(os.path.join(root, "README.txt")))
    p = os.path.join(root, "results.csv")
    if os.path.isfile(p):
        with open(p, encoding="utf-8-sig") as f:
            out["results_csv_rows"] = [r for r in csv.DictReader(f)]
    return out


def v5_3d_status(root):
    out = dict(root=root, runs_md=os.path.isfile(os.path.join(root, "RUNS_v5.md")))
    out["finished_runs"] = sorted(os.path.basename(os.path.dirname(os.path.dirname(f))) for f in glob.glob(os.path.join(root, "*", "finder", "FINDER_DONE.json")))
    return out


# ----------------------------------------------------------------------------- tables
def write_all(R, out):
    with open(os.path.join(out, "results_v51.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable(R), f, indent=1)
    # C1
    rows = []
    for tag, suite in iter_2d_suites(R):
        for m, r in suite.get("models", {}).items():
            c1 = r.get("c1", {})
            for q in ("excl_over_fof", "incl_over_fof", "excl_over_incl", "shift_fof", "shift_excl", "shift_incl"):
                rows.append(["2D", tag, m, r.get("lattice"), q] + dr_row(c1.get(q)))
            v4 = c1.get("v4_ratio_of_window_medians", {})
            rows.append(["2D", tag, m, r.get("lattice"), "v4_ratio_of_window_medians(excl window/FoF window)", v4.get("n_fof_window"), v4.get("value")] + [None] * (len(DR_COLS) - 2))
    for lab, s in R.get("d3", {}).items():
        for m, r in s["models"].items():
            for q in ("excl_over_fof", "incl_over_fof", "excl_over_incl", "m200c_over_fof", "m200m_over_fof", "m200c_over_m200m", "shift_fof", "shift_excl", "shift_m200c"):
                rows.append(["3D", lab, m, s["n_side"], q] + dr_row((r.get("c1") or {}).get(q)))
            for q, x in (r.get("sub") or {}).items():
                if isinstance(x, dict) and "n" in x:
                    rows.append(["3D", lab, m, s["n_side"], "satellites:" + q] + dr_row(x))
    wcsv(os.path.join(out, "c1_double_ratios.csv"), ["dim", "suite", "M_hm", "lattice_or_nside", "quantity"] + DR_COLS, rows)
    # C2
    rows = []
    for dim, tag, m, nl, c2 in iter_c2(R):
        for name, x in c2.items():
            if name in ("fsub_window", "completeness"):
                continue
            sp = x.get("spec") or {}
            rows.append([dim, tag, m, nl, name, sp.get("thr"), sp.get("mu"), x.get("depth_N_hm_over_thr")] + dr_row(x))
        for name, x in c2.get("completeness", {}).items():
            rows.append([dim, tag, m, nl, name, None, None, None] + dr_row(x))
    wcsv(os.path.join(out, "c2_depth_tests.csv"), ["dim", "suite", "M_hm_particles", "lattice_or_nside", "test", "thr_particles", "mu", "N_hm_over_thr"] + DR_COLS, rows)
    rows = []
    for dim, tag, m, nl, c2 in iter_c2(R):
        for mu, x in c2.get("fsub_window", {}).items():
            rows.append([dim, tag, m, nl, mu, x.get("resolved"), x.get("fsub_cdm_median"), x.get("fsub_wdm_median"), x.get("fsub_cdm_mean"), x.get("fsub_wdm_mean"),
                         x.get("fsub_cdm_frac_zero"), x.get("fsub_wdm_frac_zero")])
    wcsv(os.path.join(out, "c2_fsub.csv"), ["dim", "suite", "M_hm_particles", "lattice_or_nside", "mu_min", "resolved_at_2Mhm", "fsub_cdm_median", "fsub_wdm_median", "fsub_cdm_mean", "fsub_wdm_mean",
                                            "fsub_cdm_frac_zero", "fsub_wdm_frac_zero"], rows)
    # C3
    rows = []
    for tag, suite in iter_2d_suites(R):
        for m, r in suite.get("models", {}).items():
            c3 = r.get("c3") or {}
            for nm, x in (c3.get("own_window_shifts") or {}).items():
                rows.append([tag, m, "own_window", "shift_" + nm] + dr_row(x))
            for sel in ("window_on_excl_whole", "window_on_incl_pre"):
                for nm, x in (c3.get(sel) or {}).items():
                    if isinstance(x, dict):
                        rows.append([tag, m, sel, nm] + dr_row(x))
                    elif nm.startswith("frac"):
                        rows.append([tag, m, sel, nm, None, x] + [None] * (len(DR_COLS) - 2))
    wcsv(os.path.join(out, "c3_sub_decomposition.csv"), ["suite", "M_hm", "selection", "quantity"] + DR_COLS, rows)
    rows = []
    for v, res in R.get("reruns_a1", {}).items():
        for m, r in res.items():
            fn = r.get("frac_without_bound_central_ge_complete", {})
            for q in ("excl_over_fof", "incl_over_fof", "shift_excl", "shift_incl", "shift_fof"):
                rows.append([v, m, q, fn.get("cdm"), fn.get("wdm")] + dr_row(r["c1"].get(q)))
            rows.append([v, m, "sub_a1_shift", fn.get("cdm"), fn.get("wdm")] + dr_row(r.get("sub_a1_shift")))
            for k in ("depth_R15", "nthr_50"):
                rows.append([v, m, "excl_over_fof_" + k, fn.get("cdm"), fn.get("wdm")] + dr_row(r["c2_native_and_depth"].get(k)))
    wcsv(os.path.join(out, "c3_reruns_a1.csv"), ["variant", "M_hm", "quantity", "f_no_bound_central_cdm_ge160", "f_no_bound_central_wdm_ge160"] + DR_COLS, rows)
    # C4
    rows = []
    for lab, s in R.get("d3", {}).items():
        for m, r in s["models"].items():
            c4 = r.get("c4") or {}
            for q, x in c4.items():
                if isinstance(x, dict) and "ratio" in x:
                    rows.append([lab, m, q] + dr_row(x))
            for t in ("cdm", "wdm"):
                for q, v in (c4.get("median", {}).get(t) or {}).items():
                    rows.append([lab, m, f"median_{t}_{q}", None, v] + [None] * (len(DR_COLS) - 2))
            sp = c4.get("spearman_lnDR_m200c_fof_vs_ln_c_rhalf_ratio")
            if sp:
                rows.append([lab, m, "spearman_rho_lnDR(M200c/FoF)_vs_ln(c_W/c_C)", sp["n"], sp["rho"], None, None, None, None, None, None, None, None, sp["p_normal_approx"], None, None, None])
    wcsv(os.path.join(out, "c4_m200c.csv"), ["suite", "M_hm", "quantity"] + DR_COLS, rows)
    # C5
    rows = []
    for tag in ("c5_universality_seed1",):
        for samp, defs in (R.get(tag) or {}).items():
            for d, u in defs.items():
                for xm, x in u.items():
                    if x.get("status") != "ok":
                        rows.append([tag, samp, d, xm, x.get("status")] + [None] * 14)
                        continue
                    sp = x.get("slope_paired_boot", {})
                    md = x.get("M50_drift", {})
                    rows.append([tag, samp, d, xm, "ok", x["n_models"], x["n_bins"], x["n_entries"], x["collapse"]["chi2"], x["collapse"]["dof"], x["collapse"]["p"],
                                 x["drift"]["beta"], x["drift"]["beta_err"], x["drift"]["z"], sp.get("z"), x.get("drift_p_holm"), x.get("collapse_p_holm"),
                                 md.get("slope_dlnM50_dlog10Mhm"), md.get("z")])
    wcsv(os.path.join(out, "c5_universality.csv"), ["suite", "sample", "definition", "x_range", "status", "n_models", "n_bins", "n_entries", "collapse_chi2", "collapse_dof", "collapse_p",
                                                   "drift_beta_per_dex", "drift_beta_err", "drift_z_gls", "drift_z_paired_boot", "drift_p_holm", "collapse_p_holm",
                                                   "M50_dln_per_dex", "M50_drift_z"], rows)
    rows = []
    for samp, defs in (R.get("c5_seed_trends_3072") or {}).items():
        for d, x in defs.items():
            for q in ("curve_diff_heavy_minus_light", "curve_diff_heavy_minus_light_x_ge_0p5", "dlnM50_heavy_minus_light"):
                t = x.get(q) or {}
                rows.append([samp, d, q, t.get("n"), t.get("mean"), t.get("sd"), t.get("sem"), t.get("t"), t.get("p_t")])
    wcsv(os.path.join(out, "c5_seed_trends_3072.csv"), ["sample", "definition", "statistic", "n_seeds", "mean", "sd", "sem", "t", "p_t"], rows)
    wcsv(os.path.join(out, "c5_gated_3d.csv"), ["suite", "M_hm", "kind", "sample", "definition", "value_or_NA", "lo", "hi", "n", "publishable", "reason"], R.get("c5_gated_3d", []))
    # C6
    wcsv(os.path.join(out, "c6_R50_fix.csv"), ["suite", "M_hm", "sample", "definition", "M50", "R50_old", "R50_new", "old_was_sqrt"],
         [[c[k] for k in ("suite", "M_hm", "sample", "definition", "M50", "R50_old", "R50_new", "old_was_sqrt")] for c in R.get("c6", {}).get("changes", [])])
    # C7
    lr = R.get("c7", {}).get("rows", [])
    wcsv(os.path.join(out, "c7_literature.csv"), ["label", "included", "sample", "finder", "mass_definition", "M20", "M50", "M80", "R20", "R50", "R80", "low_mass_slope", "value_source", "label_source", "note"],
         [[r["label"], r["include"], r["sample"], r["finder"], r["mass_definition"], r["M20"], r["M50"], r["M80"], r["R20"], r["R50"], r["R80"], r["low_mass_slope"], r["value_source"], r["label_source"], r["note"]] for r in lr])
    # new 3D runs, mean +- seed scatter
    rows = []
    for k, e in (R.get("d3_seed_aggregate") or {}).items():
        for q, d in e["quantities"].items():
            rows.append([e.get("binary"), e["n_side"], e["box"], e["M_hm"], e["n_seeds"], q, d.get("n_seeds"), d.get("mean"), d.get("sd"), d.get("sem"), d.get("n_objects_total"),
                         ";".join(f"{s}:{r4(v['value'])}(n={v['n']})" for s, v in d.get("per_seed", {}).items())])
        for q, d in (e.get("v3d") or {}).items():
            rows.append([e.get("binary"), e["n_side"], e["box"], e["M_hm"], e["n_seeds"], "v3d:" + q, d.get("n_seeds_publishable"), d.get("mean"), d.get("sd"), None, None,
                         ";".join(f"{s}:{r4(v)}" for s, v in d.get("per_seed", {}).items())])
    wcsv(os.path.join(out, "d3_seed_mean_scatter.csv"), ["binary", "n_side", "box", "M_hm", "n_seeds", "quantity", "n_seeds_with_value", "mean", "seed_sd", "sem", "n_objects_total", "per_seed"], rows)
    rows = []
    for k, row in (R.get("d3_v5_combined") or {}).items():
        for q, x in row["q"].items():
            rows.append([row["label"], row["n_side"], row["box"], row["M_hm"], row.get("M_hm_ref128"), ";".join(str(v) for v in row["seeds"]), q,
                         x.get("n"), x.get("n_seeds"), x.get("ratio"), x.get("lo"), x.get("hi"), x.get("lo95"), x.get("hi95"), x.get("mean_of_seeds"),
                         x.get("seed_sd_ln"), x.get("sign_test_p"), ";".join(f"{v:.4f}" for v in x.get("per_seed") or []), ";".join(str(v) for v in x.get("n_per_seed") or []),
                         x.get("mean_of_seeds_linear"), x.get("seed_sd_linear"), x.get("gmean"), x.get("gmean_lo"), x.get("gmean_hi"), x.get("mean_ln"),
                         x.get("frac_tie"), x.get("frac_gt_1"), x.get("wilcoxon_p"), x.get("n_clusters"), x.get("cluster_sign_p"), x.get("cluster_wilcoxon_p"),
                         x.get("p_sub"), x.get("p_sub_lo"), x.get("p_sub_hi"), x.get("cond_mean_ln"), x.get("cond_mean_ln_lo"), x.get("cond_mean_ln_hi"),
                         x.get("mean_ln_nosub"), x.get("zero_width"), x.get("bootstrap"), ";".join(f"{v:.4f}" for v in x.get("per_seed_mean_ln") or [])])
    wcsv(os.path.join(out, "d3_v5_combined.csv"), ["row", "n_side", "box", "M_hm_own", "M_hm_ref128", "seeds", "quantity", "n", "n_seeds", "median", "p16", "p84", "p2.5", "p97.5",
                                                  "mean_of_seed_medians", "seed_sd_ln", "sign_test_p", "per_seed_median", "n_per_seed",
                                                  "mean_of_seed_medians_linear", "seed_sd_linear", "gmean", "gmean_lo", "gmean_hi", "mean_ln", "frac_tie", "frac_gt_1",
                                                  "wilcoxon_p", "n_clusters", "cluster_sign_p", "cluster_wilcoxon_p", "p_sub", "p_sub_lo", "p_sub_hi",
                                                  "cond_mean_ln", "cond_mean_ln_lo", "cond_mean_ln_hi", "mean_ln_nosub", "zero_width", "bootstrap", "per_seed_mean_ln"], rows)
    from . import summary
    with open(os.path.join(out, "summary_v51.txt"), "w", encoding="utf-8") as f:
        f.write(summary.text(R))


def iter_2d_suites(R):
    if "seed1_6144" in R:
        yield "seed1_6144", R["seed1_6144"]
    for lab, s in (R.get("seeds_3072") or {}).items():
        yield lab + "_3072", s
    for lab, s in (R.get("v5_2d") or {}).items():
        if s.get("models"):
            yield "v5_" + lab, s


def iter_c2(R):
    for tag, s in iter_2d_suites(R):
        for m, r in s.get("models", {}).items():
            if "c2" in r:
                yield "2D", tag, m, r.get("lattice"), r["c2"]
    for lab, s in R.get("d3", {}).items():
        for m, r in s["models"].items():
            if "c2" in r:
                yield "3D", lab, m, s["n_side"], r["c2"]

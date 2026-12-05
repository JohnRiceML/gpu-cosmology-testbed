"""Tables (CSV), headline summary and figures_v4.json built from the results dictionary."""
import csv, json, math, os
from . import experiment as ex

DEF_LABEL = {"fof": "FoF mass", "excl": "exclusive bound mass", "incl": "inclusive bound mass",
             "excl_partner": "exclusive mass of the CDM partner", "fof_partner": "FoF mass of the CDM partner",
             "incl_partner": "inclusive mass of the CDM partner", "excl_hostnorm": "exclusive mass, host-mass normalised",
             "incl_hostnorm": "inclusive mass, host-mass normalised"}
SAMPLE_LABEL = {"field": "field groups", "sub_all": "subhaloes, all paired groups", "sub_gt30": "subhaloes, groups with M_host > 30 M_hm",
                "sub_top30": "subhaloes, the 30 most massive groups"}


def r4(v):
    if v is None or isinstance(v, str):
        return v
    v = float(v)
    if not math.isfinite(v):
        return None
    return float(f"{v:.4g}")


def _w(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else v for v in r])


def _suites(res):
    """Yield (suite label, experiment result) for every analysed experiment."""
    if res.get("main", {}).get("models"):
        yield "main", res["main"]
    for k, v in res.get("legacy", {}).items():
        if v.get("models"):
            yield "legacy:" + k, v
    for k, v in res.get("seeds", {}).get("per_seed", {}).items():
        if v.get("models"):
            yield "seeds:" + k, v
    for k, v in res.get("convergence", {}).get("variants", {}).items():
        if v.get("models"):
            yield "conv:" + k, v


def write_tables(res, out):
    rows_c, rows_q, rows_f, rows_p, rows_w, rows_u, rows_d, rows_mu, rows_b = [], [], [], [], [], [], [], [], []
    for suite, e in _suites(res):
        for k, m in e["models"].items():
            for s, defs in m["curves"].items():
                for d, c in defs.items():
                    for i in range(len(c["x"])):
                        if c["n_cdm"][i] or c["n_wdm"][i]:
                            rows_c.append([suite, k, s, d, r4(c["x"][i]), r4(c["x_lo"][i]), r4(c["x_hi"][i]), c["n_cdm"][i], c["n_wdm"][i], r4(c["ratio"][i]), r4(c["err"][i])])
            for s, defs in m["quantiles"].items():
                for d, q in defs.items():
                    for lev, v in q.items():
                        rows_q.append([suite, k, s, d, lev, v.get("status"), r4(v["best"]), r4(v["lo"]), r4(v["hi"]), r4(v["lo95"]), r4(v["hi95"]),
                                       r4(v["frac_bracketed"]), r4(v.get("R_best")), r4(v.get("R_lo")), r4(v.get("R_hi"))])
            for s, defs in m.get("fit", {}).items():
                for d, f in defs.items():
                    rows_f.append([suite, k, s, d, f.get("status")] + [r4(f.get(x)) for x in ("M50", "M50_lo", "M50_hi", "s", "s_lo", "s_hi", "beta", "beta_lower_bound_95_one_sided",
                                                                                              "M20", "M80", "R50", "nll", "n_bins", "x_min_fit", "chi2", "dof", "chi2_p")] + [f.get("M50_below_range"), f.get("beta_at_bound")])
            for g, defs in m["per_object"].items():
                for d, v in defs.items():
                    if not (isinstance(v, dict) and "window" in v):
                        continue
                    for lab, b in [("window", v["window"]), ("above_complete", v["above_complete"])] + [(f"{b['x_lo']:.3g}-{b['x_hi']:.3g}", b) for b in v["bins"]]:
                        rows_p.append([suite, k, g, d, lab, b.get("n"), r4(b.get("median")), r4(b.get("err")), r4(b.get("lo")), r4(b.get("hi")),
                                       r4(b.get("log10_p16")), r4(b.get("log10_p84")), r4(b.get("frac_w_gt_c"))])
            for s, defs in m["window"].items():
                for d, v in defs.items():
                    rows_w.append([suite, k, s, d, r4(v["x_lo"]), r4(v["x_hi"]), v["n_cdm"], v["n_wdm"], r4(v["ratio"]), r4(v["err"]), v["truncated_at_completeness"]])
            u = m["upturn"]
            for which in ex.UPTURN_KEYS:
                v = u[which]
                rows_u.append([suite, k, m["lattice"], r4(u["k_peak"]), r4(u["m_lim_particles"]), which, v.get("status"), r4(v["best"]), r4(v["lo"]), r4(v["hi"]),
                               r4(v["frac_bracketed"]), r4(v["over_m_lim"]), r4(v["over_mhm"])])
            for i, mc in enumerate(u["m_centre"]):
                rows_d.append([suite, k, r4(mc), u["n_cdm_fof"][i], u["n_wdm_fof"][i], r4(u["dn_dlnm_cdm_fof"][i]), r4(u["dn_dlnm_wdm_fof"][i]), r4(u["dn_dlnm_wdm_fof_err"][i]),
                               u["n_cdm_excl"][i], u["n_wdm_excl"][i], r4(u["dn_dlnm_wdm_excl"][i]), r4(u["frac_no_bound_central_cdm"][i]), r4(u["frac_no_bound_central_wdm"][i])])
            for s, sv in m["samples"].items():
                for d, t in sv.get("mu_binned", {}).items():
                    for i in range(len(t["mu"])):
                        if t["n_cdm"][i]:
                            rows_mu.append([suite, k, s, d, r4(t["mu"][i]), t["n_cdm"][i], t["n_wdm"][i], r4(t["ratio"][i]), r4(t["err"][i])])
            for b in m["matched_central_budget"]:
                rows_b.append([suite, k, b["x_lo"], b["x_hi"], b["n"]] + [r4(b[x]) for x in ("excl_over_fof_cdm", "excl_over_fof_wdm", "incl_over_fof_cdm", "incl_over_fof_wdm", "nsat_cdm", "nsat_wdm")])
    _w(os.path.join(out, "curves.csv"), ["suite", "M_hm", "sample", "definition", "x_centre", "x_lo", "x_hi", "n_cdm", "n_wdm", "ratio", "err"], rows_c)
    _w(os.path.join(out, "quantiles.csv"), ["suite", "M_hm", "sample", "definition", "quantile", "status", "M_over_Mhm", "lo16", "hi84", "lo2.5", "hi97.5", "frac_bracketed", "R_over_Rhm", "R_lo16", "R_hi84"], rows_q)
    _w(os.path.join(out, "fits.csv"), ["suite", "M_hm", "sample", "definition", "status", "M50", "M50_lo16", "M50_hi84", "s", "s_lo16", "s_hi84", "beta", "beta_lower_bound_95",
                                        "M20", "M80", "R50", "nll", "n_bins", "x_min_fit", "chi2", "dof", "chi2_p", "M50_below_range", "beta_at_bound"], rows_f)
    _w(os.path.join(out, "per_object.csv"), ["suite", "M_hm", "group", "definition", "selection_geomean_x", "n", "median_W_over_C", "err", "lo16", "hi84", "log10_p16", "log10_p84", "frac_W_gt_C"], rows_p)
    _w(os.path.join(out, "window.csv"), ["suite", "M_hm", "sample", "definition", "x_lo", "x_hi", "n_cdm", "n_wdm", "ratio", "err", "truncated_at_completeness"], rows_w)
    _w(os.path.join(out, "upturn.csv"), ["suite", "M_hm", "lattice", "k_peak", "M_lim_particles", "curve", "status", "M_min_particles", "lo16", "hi84", "frac_bracketed", "M_min_over_M_lim", "M_min_over_M_hm"], rows_u)
    _w(os.path.join(out, "dn_dlnm.csv"), ["suite", "M_hm", "M_particles", "n_cdm_fof", "n_wdm_fof", "dn_dlnM_cdm_fof", "dn_dlnM_wdm_fof", "dn_dlnM_wdm_fof_err",
                                           "n_cdm_excl", "n_wdm_excl", "dn_dlnM_wdm_excl", "frac_no_bound_central_cdm", "frac_no_bound_central_wdm"], rows_d)
    _w(os.path.join(out, "mu_binned.csv"), ["suite", "M_hm", "sample", "definition", "mu", "n_cdm", "n_wdm", "ratio", "err"], rows_mu)
    _w(os.path.join(out, "matched_central_budget.csv"), ["suite", "M_hm", "x_lo", "x_hi", "n", "excl_over_fof_cdm", "excl_over_fof_wdm", "incl_over_fof_cdm", "incl_over_fof_wdm", "nsat_cdm", "nsat_wdm"], rows_b)
    # universality
    rows = []
    for suite, e in _suites(res):
        for s, defs in e.get("universality", {}).items():
            for d, u in defs.items():
                for tag, v in u.items():
                    for p in v["adjacent"]:
                        rows.append([suite, s, d, tag, "adjacent", "|".join(p["models"]), p["n_bins"], r4(p.get("chi2")), r4(p.get("p")), r4(p.get("max_abs_z")), r4(p.get("mean_diff_a_minus_b"))])
                    rows.append([suite, s, d, tag, "total_adjacent", "", v["total_dof"], r4(v["total_chi2"]), r4(v["total_p"]), "", ""])
                    rows.append([suite, s, d, tag, "collapse_about_mean", "", v["collapse_dof"], r4(v["collapse_chi2"]), r4(v["collapse_p"]), "", ""])
    _w(os.path.join(out, "universality.csv"), ["suite", "sample", "definition", "range", "test", "models", "dof", "chi2", "p", "max_abs_z", "mean_diff"], rows)
    # joint fits
    rows = []
    for suite, e in _suites(res):
        for s, defs in e.get("joint_fit", {}).items():
            for d, f in defs.items():
                rows.append([suite, s, d, f.get("status")] + [r4(f.get(x)) for x in ("M50", "M50_lo", "M50_hi", "s", "s_lo", "s_hi", "beta", "beta_lower_bound_95_one_sided", "M20", "M80", "nll", "n_bins", "chi2", "dof", "chi2_p")])
    _w(os.path.join(out, "joint_fits.csv"), ["suite", "sample", "definition", "status", "M50", "M50_lo16", "M50_hi84", "s", "s_lo16", "s_hi84", "beta", "beta_lower_bound_95", "M20", "M80", "nll", "n_bins", "chi2", "dof", "chi2_p"], rows)
    rows = []
    for k, a in res.get("systematics", {}).get("range", {}).items():
        for s, defs in a.items():
            for d, q in defs.items():
                for lev, v in q.items():
                    rows.append([k, s, d, lev] + [r4(v.get(x)) for x in ("fiducial", "min", "max", "bins_0.10dex", "bins_0.20dex", "m_complete_320", "m_complete_640")])
    _w(os.path.join(out, "systematics.csv"), ["M_hm", "sample", "definition", "quantile", "fiducial", "min", "max", "bins_0.10dex", "bins_0.20dex", "m_complete_320", "m_complete_640"], rows)
    # seeds
    rows = []
    for k, d in res.get("seeds", {}).get("scatter", {}).items():
        for n, v in d.items():
            rows.append([k, n, v["n_seeds"], v["n_finite"], r4(v.get("mean")), r4(v.get("sd")), r4(v.get("sem")), r4(v.get("min")), r4(v.get("max")),
                         r4(res["seeds"].get("seed1_full_resolution", {}).get(k, {}).get(n))])
    _w(os.path.join(out, "seed_scatter.csv"), ["M_hm_particles_of_run", "quantity", "n_seeds", "n_finite", "mean", "sd_seed_to_seed", "sem", "min", "max", "seed1_full_resolution"], rows)
    # convergence
    rows = []
    for var, a in res.get("convergence", {}).get("sensitivity", {}).items():
        for k, b in a.items():
            for s, c in b.items():
                for d, q in c.items():
                    for lev, v in q.items():
                        rows.append([var, k, s, d, lev, r4(v.get("variant")), r4(v.get("base")), r4(v.get("ratio")), r4(v.get("ratio_err")), r4(v.get("z")), v.get("error_model")])
    _w(os.path.join(out, "convergence.csv"), ["variant", "M_hm_particles_of_run", "sample", "definition", "quantile", "variant_value", "control_value", "ratio", "ratio_err", "z", "error_model"], rows)
    _w(os.path.join(out, "refs3d.csv"), ["label", "M20", "M50", "M80", "R20", "R50", "R80", "low_mass_slope", "source"],
       [[r["label"]] + [r4(x) for x in r["M"]] + [r4(x) for x in r["R"]] + [r4(r["slope"]), r["source"]] for r in res["refs3d"] if "M" in r])


# ----------------------------------------------------------------------------- headline
def headline(res):
    h = {}
    main = res.get("main", {})
    if main.get("models"):
        keys = sorted(main["models"], key=float)
        h["models"] = keys
        q = {}
        for s in ("field", "sub_all", "sub_gt30", "sub_top30"):
            for d in ex.MAIN_DEFS[s]:
                for k in keys:
                    v = main["models"][k]["quantiles"].get(s, {}).get(d)
                    if v:
                        q.setdefault(s, {}).setdefault(d, {})[k] = {lev: dict(M=r4(x["best"]), lo=r4(x["lo"]), hi=r4(x["hi"]), R=r4(x.get("R_best")), status=x.get("status")) for lev, x in v.items()}
        h["quantiles_M_over_Mhm"] = q
        h["universality_chi2"] = {s: {d: {tag: dict(chi2=r4(u["total_chi2"]), dof=u["total_dof"], p=r4(u["total_p"]), collapse_chi2=r4(u["collapse_chi2"]), collapse_dof=u["collapse_dof"], collapse_p=r4(u["collapse_p"]))
                                          for tag, u in v.items()} for d, v in defs.items()} for s, defs in main.get("universality", {}).items()}
        h["per_object_shift_window"] = {k: {g: {d: dict(median=r4(v["window"].get("median")), err=r4(v["window"].get("err")), n=v["window"].get("n"), above_complete=v["window"].get("window_above_complete"))
                                                for d, v in defs.items() if isinstance(v, dict) and "window" in v} for g, defs in main["models"][k]["per_object"].items()} for k in keys}
        h["per_object_shift_all_above_complete"] = {k: {g: {d: dict(median=r4(v["above_complete"].get("median")), err=r4(v["above_complete"].get("err")), n=v["above_complete"].get("n"))
                                                            for d, v in defs.items() if isinstance(v, dict) and "window" in v} for g, defs in main["models"][k]["per_object"].items()} for k in keys}
        h["excess_window_ratio"] = {k: {s: {d: dict(ratio=r4(v["ratio"]), err=r4(v["err"]), n_cdm=v["n_cdm"], truncated=v["truncated_at_completeness"]) for d, v in defs.items()}
                                        for s, defs in main["models"][k]["window"].items()} for k in keys}
        h["upturn_particles"] = {k: {w: dict(M_min=r4(main["models"][k]["upturn"][w]["best"]), lo=r4(main["models"][k]["upturn"][w]["lo"]), hi=r4(main["models"][k]["upturn"][w]["hi"]),
                                             status=main["models"][k]["upturn"][w].get("status"), over_M_lim=r4(main["models"][k]["upturn"][w]["over_m_lim"])) for w in ex.UPTURN_KEYS} for k in keys}
        h["upturn_scaling_with_k_peak"] = main.get("upturn_scaling")
        sysr = res.get("systematics", {}).get("range", {})
        h["M50_systematics_range"] = {k: {s: {d: {x: r4(v["M50"].get(x)) for x in ("fiducial", "min", "max", "bins_0.10dex", "bins_0.20dex", "m_complete_320", "m_complete_640")}
                                              for d, v in defs.items() if "hostnorm" not in d} for s, defs in a.items()} for k, a in sysr.items()}
        h["joint_fit"] = {s: {d: {x: r4(f.get(x)) for x in ("M50", "M50_lo", "M50_hi", "s", "s_lo", "s_hi", "beta", "beta_lower_bound_95_one_sided", "chi2", "dof", "chi2_p")} for d, f in defs.items() if f.get("status") == "ok"}
                          for s, defs in main.get("joint_fit", {}).items()}
    sd = res.get("seeds", {})
    if sd.get("scatter"):
        pick = {}
        for k, d in sd["scatter"].items():
            pick[k] = {n: dict(mean=r4(v.get("mean")), sd=r4(v.get("sd")), sem=r4(v.get("sem")), n=v["n_finite"], seed1_full_res=r4(sd.get("seed1_full_resolution", {}).get(k, {}).get(n)))
                       for n, v in d.items() if n.startswith(("M50|", "shift_window|", "window|sub_all|excl", "window|sub_top30|excl", "window|field|", "upturn|"))}
        h["seed_scatter"] = pick
        h["seed_universality_summed"] = {s: {d: {tag: {x: r4(e.get(x)) for x in ("chi2", "dof", "p", "n_seeds", "mean_diff_light_minus_heavy", "mean_diff_sem")} for tag, e in u.items()}
                                             for d, u in defs.items()} for s, defs in sd.get("universality_summed", {}).items()}
    cv = res.get("convergence", {}).get("sensitivity")
    if cv:
        h["convergence_M50_ratio_to_control"] = {var: {k: {s: {d: dict(ratio=r4(q["M50"].get("ratio")), err=r4(q["M50"].get("ratio_err")), z=r4(q["M50"].get("z"))) for d, q in c.items()} for s, c in b.items()}
                                                       for k, b in a.items()} for var, a in cv.items()}
    if res.get("upturn_resolution"):
        h["upturn_resolution"] = res["upturn_resolution"]
    return h


# ----------------------------------------------------------------------------- figures
MODEL_STYLE = "points with error bars"


def _curve_series(m, s, d, label, nmin=5, xmax=100.0):
    c = m["curves"].get(s, {}).get(d)
    if not c:
        return None
    k = [i for i in range(len(c["x"])) if c["n_cdm"][i] >= nmin and c["ratio"][i] is not None and c["x"][i] <= xmax]
    if not k:
        return None
    return dict(label=label, x=[r4(c["x"][i]) for i in k], y=[r4(c["ratio"][i]) for i in k], yerr=[r4(c["err"][i]) for i in k], style=MODEL_STYLE)


def figures(res, src_note):
    figs = []
    main = res.get("main", {})
    keys = sorted(main.get("models", {}), key=float)
    uni = main.get("universality", {})

    def chi(s, d):
        u = uni.get(s, {}).get(d, {}).get("x_le_10")
        return f"adjacent-model chi2 = {u['total_chi2']:.1f} for {u['total_dof']} shared bins at M <= 10 M_hm (p = {u['total_p']:.2g})" if u and u["total_dof"] else "no shared bins"

    # fig 1/2: universality per definition
    for fid, s, defs in (("fig1_universality_field", "field", ("fof", "excl", "incl", "excl_partner")),
                         ("fig2_universality_subhaloes", "sub_all", ("excl", "incl", "excl_partner", "incl_partner"))):
        for d in defs:
            ser = [x for x in (_curve_series(main["models"][k], s, d, f"M_hm = {k} m_p") for k in keys) if x]
            if not ser:
                continue
            figs.append(dict(id=f"{fid}_{d}", title=f"WDM/CDM count ratio of {SAMPLE_LABEL[s]} in {DEF_LABEL[d]}, all models in M/M_hm",
                             caption=(f"Universality test. Each series is one WDM model of the 6144^2 suite; bins are 0.15 dex in M/M_hm, shared by all models, "
                                      f"and start at the completeness limit of 160 particles of each model. Errors: pair bootstrap "
                                      f"({'box patches' if s == 'field' else 'paired groups'}). If the suppression is a function of M/M_hm only, the series coincide. "
                                      f"Result: {chi(s, d)}. Bins with fewer than 5 CDM objects are not drawn. Source: {src_note}, curves.csv and universality.csv."),
                             x_label="M / M_hm", y_label="N_WDM / N_CDM", x_scale="log", y_scale="linear", y_range=[0.0, 1.6], series=ser))
    # fig 3: quantiles in R/R_hm vs 3D
    cats, y20, y50, y80, e50lo, e50hi = [], [], [], [], [], []
    for s, d, lab in (("field", "fof", "2D field, FoF"), ("field", "incl", "2D field, inclusive"), ("field", "excl", "2D field, exclusive"),
                      ("sub_all", "excl", "2D subhaloes, exclusive M_peak"), ("sub_all", "incl", "2D subhaloes, inclusive M_peak"),
                      ("sub_all", "excl_partner", "2D subhaloes, CDM-partner M_peak")):
        for k in keys:
            q = main["models"][k]["quantiles"].get(s, {}).get(d)
            if not q or q["M50"]["best"] is None:
                continue
            cats.append(f"{lab}, M_hm={k}")
            y20.append(r4(q["M20"].get("R_best"))); y50.append(r4(q["M50"].get("R_best"))); y80.append(r4(q["M80"].get("R_best")))
            e50lo.append(r4(q["M50"]["R_best"] - q["M50"]["R_lo"]) if q["M50"].get("R_lo") else None)
            e50hi.append(r4(q["M50"]["R_hi"] - q["M50"]["R_best"]) if q["M50"].get("R_hi") else None)
    for r in res["refs3d"]:
        if "M" in r:
            cats.append(r["label"]); y20.append(r4(r["R"][0])); y50.append(r4(r["R"][1])); y80.append(r4(r["R"][2])); e50lo.append(None); e50hi.append(None)
    if cats:
        figs.append(dict(id="fig3_quantiles_lagrangian_radius", title="Suppression quantiles in Lagrangian radius: three 2D mass definitions against 3D",
                         caption=("R_q/R_hm = (M_q/M_hm)^(1/d) at which the WDM/CDM ratio is 0.2, 0.5, 0.8. 2D: isotonic interpolation of the binned ratio, only models whose "
                                  "M50 lies above the completeness limit are listed (null: quantile not bracketed above 160 particles). 3D: published parametric forms and the "
                                  "Stuecker et al. 2022 quantiles derived by the WDM referee (panel_findings.md, section B). The two COZMIC I entries are the posterior maximum and the "
                                  f"marginal medians, not a credible interval. Source: {src_note}, quantiles.csv and refs3d.csv."),
                         x_label="measurement", y_label="R_q / R_hm", x_scale="category", y_scale="log", y_range=[0.2, 3.0],
                         series=[dict(label="R20 / R_hm (f = 0.2)", x=cats, y=y20, style="points"),
                                 dict(label="R50 / R_hm (f = 0.5)", x=cats, y=y50, yerr_lo=e50lo, yerr_hi=e50hi, style="points with error bars"),
                                 dict(label="R80 / R_hm (f = 0.8)", x=cats, y=y80, style="points")]))
    # fig 4: per-object shift against M/M_hm, one figure per mass definition
    for g, d, lab in (("sub", "excl", "matched subhaloes, exclusive M_peak"), ("sub", "incl", "matched subhaloes, inclusive M_peak"),
                      ("field", "excl", "matched field centrals, exclusive bound mass"), ("field", "incl", "matched field groups, inclusive bound mass"),
                      ("field", "fof", "matched field groups, FoF mass")):
        ser = []
        for k in keys:
            bins = main["models"][k]["per_object"].get(g, {}).get(d, {}).get("bins", [])
            bb = [b for b in bins if b.get("median") is not None and b["n"] >= 10]
            if bb:
                ser.append(dict(label=f"M_hm = {k} m_p", x=[r4(b["x_geomean"]) for b in bb], y=[r4(b["median"]) for b in bb], yerr=[r4(b["err"]) for b in bb], style=MODEL_STYLE))
        if ser:
            figs.append(dict(id=f"fig4_per_object_shift_{g}_{d}", title=f"The same objects in WDM and CDM: median mass ratio of {lab}",
                             caption=("Median M_WDM/M_CDM of object-matched pairs (tracer-ID matching) in half-dex bins of the pair geometric-mean mass (which avoids regression "
                                      "bias), above the completeness limit of 160 particles; bins with fewer than 10 pairs are not drawn. Errors: bootstrap over pairs. "
                                      f"Source: {src_note}, per_object.csv."),
                             x_label="sqrt(M_WDM M_CDM) / M_hm", y_label="median M_WDM / M_CDM", x_scale="log", y_scale="linear", y_range=[0.7, 1.6], y_guides=[1.0], series=ser))
    # fig 5: seed scatter
    sd = res.get("seeds", {})
    if sd.get("scatter"):
        ser = []
        for k, d in sd["scatter"].items():
            for n, lab in (("M50|field|fof", "M50/M_hm, field FoF"), ("M50|field|incl", "M50/M_hm, field inclusive"), ("M50|field|excl", "M50/M_hm, field exclusive"),
                           ("M50|sub_all|excl", "M50/M_hm, subhalo exclusive M_peak"), ("M50|sub_all|incl", "M50/M_hm, subhalo inclusive M_peak"),
                           ("shift_window|sub|excl", "per-object shift in the 1.06-6.67 M_hm window, subhalo exclusive M_peak"), ("shift_window|sub|incl", "per-object shift in the window, subhalo inclusive M_peak"),
                           ("shift_window|field|excl", "per-object shift in the window, field exclusive"), ("shift_window|field|fof", "per-object shift in the window, field FoF"),
                           ("window|sub_all|excl", "excess-window count ratio, subhalo exclusive M_peak"), ("window|sub_all|excl_partner", "excess-window count ratio, subhaloes at CDM-partner M_peak")):
                v = d.get(n)
                if not v or v["n_finite"] < 2:
                    continue
                labs = sorted(v["values"], key=lambda t: int("".join(c for c in t if c.isdigit()) or 0))
                ser.append(dict(label=f"{lab}; M_hm = {k} particles of the 3072^2 runs; mean {v['mean']:.3f}, seed-to-seed sd {v['sd']:.3f}",
                                x=labs, y=[r4(v["values"][t]) for t in labs], style="points"))
        figs.append(dict(id="fig5_seed_scatter", title="Seed-to-seed scatter at 3072^2",
                         caption=("One point per random seed. The 3072^2 runs have 4x the particle mass of the main suite, so the completeness limit of 160 particles is 640 base "
                                  f"particle masses and M_hm is 4x smaller in particles. Source: {src_note}, seed_scatter.csv."),
                         x_label="seed", y_label="value", x_scale="category", y_scale="linear", series=ser))
    # fig 6: fragmentation upturn
    ser = []
    for k in keys:
        u = main["models"][k]["upturn"]
        i = [j for j in range(len(u["m_centre"])) if u["n_wdm_fof"][j] > 0 and u["m_centre"][j] <= 3e4]
        ser.append(dict(label=f"WDM M_hm = {k}: dn/dlnM in FoF mass (minimum of WDM/CDM ratio at {r4(u['min_ratio_fof']['best'])} particles; transcribed M_lim = {r4(u['m_lim_particles'])})",
                        x=[r4(u["m_centre"][j]) for j in i], y=[r4(u["dn_dlnm_wdm_fof"][j]) for j in i], yerr=[r4(u["dn_dlnm_wdm_fof_err"][j]) for j in i], style="line with error bars"))
    if keys:
        u = main["models"][keys[0]]["upturn"]
        i = [j for j in range(len(u["m_centre"])) if u["n_cdm_fof"][j] > 0 and u["m_centre"][j] <= 3e4]
        ser.append(dict(label="CDM: dn/dlnM in FoF mass", x=[r4(u["m_centre"][j]) for j in i], y=[r4(u["dn_dlnm_cdm_fof"][j]) for j in i], style="dashed line"))
        figs.append(dict(id="fig6a_fragmentation_dn_dlnM", title="Field-group mass functions down to 20 particles",
                         caption=("dn/dlnM per unit area of all FoF groups, 0.1-dex bins from the finder minimum of 20 particles, errors from the patch bootstrap. "
                                  "The upturn masses in the legend are the minima of the WDM/CDM ratio. "
                                  f"Source: {src_note}, dn_dlnm.csv and upturn.csv."),
                         x_label="M_FoF (particles)", y_label="dn / dlnM (per unit area)", x_scale="log", y_scale="log", series=ser))
        ser = []
        for which, lab in (("min_ratio_fof", "minimum of WDM/CDM ratio, FoF mass"), ("min_ratio_excl", "minimum of WDM/CDM ratio, central bound mass"), ("min_dn_excl", "minimum of WDM dn/dlnM, central bound mass"),
                           ("m_half_bound_wdm", "FoF mass above which half of the WDM groups have a bound central")):
            x, y, lo, hi = [], [], [], []
            for k in keys:
                u = main["models"][k]["upturn"]
                v = u[which]
                if v.get("status") == "ok" and v["best"]:
                    x.append(r4(u["k_peak"])); y.append(r4(v["best"]))
                    lo.append(r4(v["best"] - v["lo"]) if v["lo"] else None); hi.append(r4(v["hi"] - v["best"]) if v["hi"] else None)
            if x:
                sc = main.get("upturn_scaling", {}).get(which, {})
                extra = f"; fitted slope {sc['slope']:.2f}" + (f" +- {sc['slope_err']:.2f}" if "slope_err" in sc else "") if "slope" in sc else ""
                ser.append(dict(label=f"6144^2: {lab}{extra}", x=x, y=y, yerr_lo=lo, yerr_hi=hi, style=MODEL_STYLE))
        x = [r4(main["models"][k]["upturn"]["k_peak"]) for k in keys]
        ser.append(dict(label="Wang & White transcription M_lim = 4.09 / (d k_peak) particles (slope -1), 6144^2", x=x, y=[r4(main["models"][k]["upturn"]["m_lim_particles"]) for k in keys], style="line"))
        for row in res.get("upturn_resolution", {}).get("rows", []):
            if row.get("coarse_particles") is not None:
                ser.append(dict(label=f"3072^2 ({row['source']}), {row['curve']}: in base particle masses", x=[r4(row["k_peak"])], y=[r4(row["coarse_in_base_particles"])],
                                yerr=[r4(row.get("coarse_err_in_base_particles"))], style=MODEL_STYLE))
        figs.append(dict(id="fig6b_upturn_scaling", title="Upturn mass against k_peak and resolution",
                         caption=("Mass of the low-mass upturn minimum against the wavenumber k_peak at which k^2 P(k) of each WDM model peaks. The transcribed Wang & White limit predicts "
                                  "M_min proportional to d/k_peak: slope -1 at fixed spacing d, and a factor 2 in mass (0.5 in particle number) between 3072^2 and 6144^2. "
                                  f"Models with no resolved minimum above 20 particles are absent. Source: {src_note}, upturn.csv, results_v4.json upturn_resolution."),
                         x_label="k_peak", y_label="upturn mass (base particle masses)", x_scale="log", y_scale="log", series=ser))
    # fig 7: convergence
    cv = res.get("convergence", {}).get("sensitivity")
    if cv:
        names = {"eta_half": "time step / 2", "mesh2048": "mesh 2048^2", "eps2x": "softening x 2", "np3072": "particle mass x 4", "seed2": "second seed (not convergence)"}
        ser = []
        for s, d, lab in (("field", "fof", "M50, field FoF"), ("field", "incl", "M50, field inclusive"), ("field", "excl", "M50, field exclusive"),
                          ("sub_all", "excl", "M50, subhalo exclusive M_peak"), ("sub_all", "incl", "M50, subhalo inclusive M_peak"), ("sub_all", "excl_partner", "M50, subhalo CDM-partner M_peak")):
            x, y, e = [], [], []
            for var in ("eta_half", "mesh2048", "eps2x", "np3072", "seed2"):
                for k, b in cv.get(var, {}).items():
                    v = b.get(s, {}).get(d, {}).get("M50", {})
                    if v.get("ratio"):
                        x.append(names[var]); y.append(r4(v["ratio"])); e.append(r4(v.get("ratio_err")))
            if x:
                ser.append(dict(label=lab, x=x, y=y, yerr=e, style=MODEL_STYLE))
        figs.append(dict(id="fig7_convergence_by_definition", title="Convergence suite: M50 of the M_hm = 3000 model, variant over control, per mass definition",
                         caption=("Ratio of the isotonic M50/M_hm of each variant to the control run. Field quantities of same-seed variants use a paired patch bootstrap (shared "
                                  "multiplicities, so cosmic variance cancels); subhalo quantities and the second seed use independent errors added in quadrature. "
                                  f"Source: {src_note}, convergence.csv."),
                         x_label="variant", y_label="M50(variant) / M50(control)", x_scale="category", y_scale="log", y_range=[0.5, 2.0], y_guides=[0.9, 1.0, 1.1], series=ser))
    return figs

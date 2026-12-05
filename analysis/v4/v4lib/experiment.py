"""Experiment-level analyses: all models of a suite, universality, joint fits, upturn scaling,
seed scatter and convergence sensitivities."""
import math, os, time
import numpy as np
from . import io, core
from . import stats as st

MAIN_DEFS = {"field": ("fof", "excl", "incl", "excl_partner", "fof_partner", "incl_partner"),
             "sub_all": ("excl", "incl", "excl_partner", "incl_partner", "excl_hostnorm", "incl_hostnorm"),
             "sub_gt30": ("excl", "incl", "excl_partner", "incl_partner", "excl_hostnorm", "incl_hostnorm"),
             "sub_top30": ("excl", "incl", "excl_partner", "incl_partner", "excl_hostnorm", "incl_hostnorm")}


UPTURN_KEYS = ("min_ratio_fof", "min_ratio_excl", "min_dn_excl", "min_dn_fof", "m_half_bound_wdm")


def key_of(mhm):
    return f"{mhm:g}"


def analyse_experiment(exp_dir, cfg, cache=None, need_flags=True, log=print, only_mhm=None):
    """Analyse every complete WDM model of exp_dir against the CDM run of the same directory."""
    cdm, wdm, pending = io.find_models(exp_dir, need_flags)
    out = dict(dir=os.path.abspath(exp_dir), pending=pending, models={})
    if cdm is None or not wdm:
        out["status"] = "no complete cdm + wdm pair"
        return out
    t0 = time.time()
    C = io.load_model(cdm, cache)
    out.update(status="ok", lattice=C.lattice, box=C.box, seed=C.seed, particle_mass=C.mp, cdm_dir=C.dir,
               cdm_variant=C.variant)
    for mhm, d in wdm.items():
        if only_mhm and not any(abs(mhm / m - 1) < 0.02 for m in only_mhm):
            continue
        W = io.load_model(d, cache)
        if W.lattice != C.lattice or W.box != C.box:
            raise ValueError(f"{d}: lattice/box differ from the CDM run")
        out["models"][key_of(mhm)] = core.analyse_pair(C, W, cfg, keep_boot=True)
        chk = pairing_check(exp_dir, W.name, out["models"][key_of(mhm)]["_pairs"])
        if chk:
            out["models"][key_of(mhm)]["pairing"]["check_vs_cosmo_analysis_pairing_csv"] = chk
        log(f"    {os.path.basename(exp_dir)} M_hm={mhm:g}: done ({time.time() - t0:.0f} s)")
    out["universality"] = universality(out["models"], cfg)
    out["joint_fit"] = joint_fit(out["models"], cfg) if cfg.do_fit and len(out["models"]) > 1 else {}
    out["upturn_scaling"] = upturn_scaling(out["models"])
    return out


def pairing_check(exp_dir, wdm_name, pairs):
    """Compare the tracer-based group pairing with analysis/pairing.csv of cosmo-analysis (the
    particle-membership pairing used in v1-v3), where that file exists."""
    import csv
    p = os.path.join(exp_dir, "analysis", "pairing.csv")
    if not os.path.isfile(p):
        return None
    ref = {}
    with open(p, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["model"] == wdm_name and r["wdm_host_id"] not in ("", "-1"):
                ref[int(r["cdm_host_id"])] = int(r["wdm_host_id"])
    if not ref:
        return None
    mine = dict(zip(pairs[0].tolist(), pairs[1].tolist()))
    both = [c for c in mine if c in ref]
    return dict(n_v4=len(mine), n_reference=len(ref), n_cdm_hosts_in_both=len(both),
                frac_same_wdm_partner=float(np.mean([mine[c] == ref[c] for c in both])) if both else None)


def strip(o):
    """Drop the private bootstrap arrays (keys starting with '_') for JSON output."""
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


# ----------------------------------------------------------------------------- universality
def _overlap(ca, cb, cfg, x_max):
    """Shared-bin comparison of two curves: returns list of (x, ra, ea, rb, eb)."""
    ia = {round(math.log10(x) / cfg.dex * 2): i for i, x in enumerate(ca["x"])}
    rows = []
    for j, x in enumerate(cb["x"]):
        i = ia.get(round(math.log10(x) / cfg.dex * 2))
        if i is None or x > x_max:
            continue
        ra, ea, rb, eb = ca["ratio"][i], ca["err"][i], cb["ratio"][j], cb["err"][j]
        if None in (ra, ea, rb, eb) or ea <= 0 or eb <= 0:
            continue
        if ca["n_cdm"][i] < cfg.min_ncdm_univ or cb["n_cdm"][j] < cfg.min_ncdm_univ:
            continue
        rows.append((x, ra, ea, rb, eb))
    return rows


def universality(models, cfg):
    """Self-similarity test: do the suppression curves of different M_hm coincide in M/M_hm?

    For every sample and mass definition:
      adjacent : chi2 = sum over shared M/M_hm bins of (r_a - r_b)^2 / (e_a^2 + e_b^2) for each
                 pair of adjacent models (bootstrap errors; bins need N_cdm >= min_ncdm_univ in
                 both models and lie above both completeness limits);
      total    : the sum over adjacent pairs;
      collapse : chi2 of all models about their inverse-variance mean per bin.
    Each is given for all shared bins with M <= 30 M_hm and for the transition region M <= 10 M_hm.
    Models share the phases of one realisation, so cosmic variance partly cancels and the errors
    are, if anything, overestimated: a large chi2 is a real failure of universality.
    """
    keys = sorted(models, key=float)
    out = {}
    if len(keys) < 2:
        return out
    for sname, defs in MAIN_DEFS.items():
        for d in defs:
            entry = {}
            for tag, x_max in (("x_le_30", 30.0), ("x_le_10", 10.0)):
                pairs, tot, ndf = [], 0.0, 0
                for a, b in zip(keys[:-1], keys[1:]):
                    try:
                        ca, cb = models[a]["curves"][sname][d], models[b]["curves"][sname][d]
                    except KeyError:
                        continue
                    rows = _overlap(ca, cb, cfg, x_max)
                    if not rows:
                        pairs.append(dict(models=[a, b], n_bins=0))
                        continue
                    z = np.array([(ra - rb) / math.hypot(ea, eb) for x, ra, ea, rb, eb in rows])
                    c2 = float((z ** 2).sum())
                    pairs.append(dict(models=[a, b], n_bins=len(rows), chi2=c2, p=st.chi2_sf(c2, len(rows)), max_abs_z=float(np.abs(z).max()),
                                      mean_diff_a_minus_b=float(np.mean([ra - rb for x, ra, ea, rb, eb in rows])),
                                      x=[r[0] for r in rows], z=z.tolist()))
                    tot += c2; ndf += len(rows)
                # collapse about the mean
                bins = {}
                for k in keys:
                    try:
                        c = models[k]["curves"][sname][d]
                    except KeyError:
                        continue
                    for i, x in enumerate(c["x"]):
                        if x <= x_max and c["ratio"][i] is not None and c["err"][i] and c["err"][i] > 0 and c["n_cdm"][i] >= cfg.min_ncdm_univ:
                            bins.setdefault(round(math.log10(x) / cfg.dex * 2), []).append((c["ratio"][i], c["err"][i]))
                c2c, ndc = 0.0, 0
                for v in bins.values():
                    if len(v) < 2:
                        continue
                    r, e = np.array(v).T
                    w = 1 / e ** 2
                    c2c += float((w * (r - (w * r).sum() / w.sum()) ** 2).sum()); ndc += len(v) - 1
                entry[tag] = dict(adjacent=pairs, total_chi2=tot, total_dof=ndf, total_p=st.chi2_sf(tot, ndf) if ndf else None,
                                  chi2_per_dof=tot / ndf if ndf else None,
                                  collapse_chi2=c2c, collapse_dof=ndc, collapse_p=st.chi2_sf(c2c, ndc) if ndc else None,
                                  collapse_chi2_per_dof=c2c / ndc if ndc else None)
            out.setdefault(sname, {})[d] = entry
    return out


# ----------------------------------------------------------------------------- joint fit
def joint_fit(models, cfg):
    """One (M50, s, beta) for all models of the suite, per sample and definition."""
    out = {}
    keys = sorted(models, key=float)
    for sname, defs in core.FIT_DEFS.items():
        for d in defs:
            lo, hi, nc, nw, cb, wb = [], [], [], [], [], []
            for k in keys:
                c = models[k]["curves"].get(sname, {}).get(d)
                b = models[k].get("_boot", {}).get((sname, d))
                if c is None or b is None:
                    continue
                lo.append(np.array(c["x_lo"])); hi.append(np.array(c["x_hi"])); nc.append(b["c0"]); nw.append(b["w0"])
                cb.append(b["cb"]); wb.append(b["wb"])
            if not lo:
                continue
            nb = min(len(x) for x in cb)
            out.setdefault(sname, {})[d] = core.fit_one(np.concatenate(lo), np.concatenate(hi), np.concatenate(nc), np.concatenate(nw),
                                                        np.concatenate([x[:nb] for x in cb], axis=1), np.concatenate([x[:nb] for x in wb], axis=1), cfg)
    return out


# ----------------------------------------------------------------------------- upturn scaling
def upturn_scaling(models):
    """Upturn minimum against k_peak across the models of one suite (fixed particle spacing).
    The Wang & White transcription predicts M_min proportional to d / k_peak: slope -1."""
    out = {}
    for which in UPTURN_KEYS:
        pts = []
        for k in sorted(models, key=float):
            u = models[k]["upturn"]
            if u[which].get("status") == "ok" and u[which]["best"]:
                pts.append((u["k_peak"], u[which]["best"], u["m_lim_particles"], float(k)))
        d = dict(models=[p[3] for p in pts], k_peak=[p[0] for p in pts], m_min_particles=[p[1] for p in pts],
                 m_lim_particles=[p[2] for p in pts], m_min_over_m_lim=[p[1] / p[2] for p in pts], predicted_slope=-1.0)
        if len(pts) >= 2:
            x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
            A = np.vstack([x, np.ones(len(x))]).T
            coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
            d["slope"] = float(coef[0])
            if len(pts) >= 3:
                s2 = float(((y - A @ coef) ** 2).sum() / (len(pts) - 2))
                d["slope_err"] = float(math.sqrt(s2 / ((x - x.mean()) ** 2).sum()))
        out[which] = d
    return out


# ----------------------------------------------------------------------------- scalars for seeds / convergence
def scalars(model):
    """Flat {name: value} of the headline numbers of one model (for seed scatter)."""
    s = {}
    for sname, defs in model["quantiles"].items():
        for d, q in defs.items():
            for lev, v in q.items():
                s[f"{lev}|{sname}|{d}"] = v["best"]
    for sname, defs in model.get("fit", {}).items():
        for d, f in defs.items():
            if f.get("status") == "ok":
                s[f"fitM50|{sname}|{d}"] = f["M50"]
                s[f"fit_s|{sname}|{d}"] = f["s"]
    for grp, defs in model["per_object"].items():
        for d, v in defs.items():
            if isinstance(v, dict) and "window" in v:
                s[f"shift_window|{grp}|{d}"] = v["window"].get("median")
                s[f"shift_all|{grp}|{d}"] = v["above_complete"].get("median")
    for sname, defs in model["window"].items():
        for d, v in defs.items():
            s[f"window|{sname}|{d}"] = v["ratio"]
    for which in UPTURN_KEYS:
        s[f"upturn|{which}"] = model["upturn"][which]["best"]
    s["upturn|m_half_bound_cdm"] = model["upturn"]["m_half_bound_cdm"]["best"]
    return s


def seed_scatter(per_seed):
    """per_seed: {seed label: experiment result}.  Returns {M_hm: {scalar: stats}}."""
    out = {}
    mk = sorted({k for r in per_seed.values() for k in r.get("models", {})}, key=float)
    for k in mk:
        rows = {lab: scalars(r["models"][k]) for lab, r in per_seed.items() if k in r.get("models", {})}
        names = sorted({n for v in rows.values() for n in v})
        d = {}
        for n in names:
            vals = {lab: v.get(n) for lab, v in rows.items()}
            a = np.array([x for x in vals.values() if x is not None and math.isfinite(x)], float)
            e = dict(n_seeds=len(rows), n_finite=int(len(a)), values=vals)
            if len(a) >= 2:
                e.update(mean=float(a.mean()), median=float(np.median(a)), sd=float(a.std(ddof=1)), sem=float(a.std(ddof=1) / math.sqrt(len(a))),
                         min=float(a.min()), max=float(a.max()))
            elif len(a) == 1:
                e.update(mean=float(a[0]))
            d[n] = e
        out[k] = d
    return out


def universality_summed(per_seed):
    """Sum of the adjacent-model universality chi2 over independent seeds, per sample and definition."""
    out = {}
    for lab, r in per_seed.items():
        for s, defs in r.get("universality", {}).items():
            for d, u in defs.items():
                for tag, v in u.items():
                    e = out.setdefault(s, {}).setdefault(d, {}).setdefault(tag, dict(chi2=0.0, dof=0, n_seeds=0, per_seed={}))
                    if v["total_dof"]:
                        e["chi2"] += v["total_chi2"]; e["dof"] += v["total_dof"]; e["n_seeds"] += 1
                        e["per_seed"][lab] = dict(chi2=v["total_chi2"], dof=v["total_dof"], p=v["total_p"],
                                                  mean_diff=[p.get("mean_diff_a_minus_b") for p in v["adjacent"]], models=[p["models"] for p in v["adjacent"]])
    for s, defs in out.items():
        for d, u in defs.items():
            for tag, e in u.items():
                e["p"] = st.chi2_sf(e["chi2"], e["dof"]) if e["dof"] else None
                e["chi2_per_dof"] = e["chi2"] / e["dof"] if e["dof"] else None
                md = [x["mean_diff"][0] for x in e["per_seed"].values() if x["mean_diff"] and x["mean_diff"][0] is not None]
                if len(md) >= 2:
                    e["mean_diff_light_minus_heavy"] = float(np.mean(md)); e["mean_diff_sem"] = float(np.std(md, ddof=1) / math.sqrt(len(md)))
    return out


def convergence(variants, base="control"):
    """variants: {name: experiment result (with _boot)}.  Ratio variant/base of M20, M50, M80
    per sample and mass definition.

    Field quantities of runs with the same seed use the SAME patch-bootstrap multiplicities in
    both runs, so the error of the ratio is the spread of the replicate-by-replicate ratio
    (correlated cosmic variance cancels).  Otherwise the errors are added in quadrature.
    """
    out = {}
    if base not in variants or not variants[base].get("models"):
        return out
    for name, r in variants.items():
        if name == base or not r.get("models"):
            continue
        for k, m in r["models"].items():
            # the same WDM model = the same M_hm in mass units (the particle number differs with resolution)
            b = next((bm for bm in variants[base]["models"].values() if abs(bm["M_hm_mass"] / m["M_hm_mass"] - 1) < 0.02), None)
            if b is None:
                continue
            same_seed = r.get("seed") == variants[base].get("seed")
            for sname, defs in m["quantiles"].items():
                for d, q in defs.items():
                    for li, lev in enumerate(("M20", "M50", "M80")):
                        v, v0 = q[lev], b["quantiles"][sname][d][lev]
                        e = dict(variant=v["best"], base=v0["best"], variant_lo=v["lo"], variant_hi=v["hi"], base_lo=v0["lo"], base_hi=v0["hi"],
                                 variant_status=v.get("status"), base_status=v0.get("status"))
                        if v["best"] and v0["best"]:
                            e["ratio"] = v["best"] / v0["best"]
                            ba, bb = m["_boot"][(sname, d)], b["_boot"][(sname, d)]
                            key = "qb" if sname == "field" else "qb_patch"
                            if same_seed and key in ba and key in bb and len(ba[key]) == len(bb[key]):
                                rr = ba[key][:, li] / bb[key][:, li]
                                rr = rr[np.isfinite(rr)]
                                if len(rr) >= 0.5 * len(ba[key]):
                                    e["ratio_err"] = float(rr.std(ddof=1)); e["error_model"] = "paired patch bootstrap"
                                    e["ratio_lo"], e["ratio_hi"] = (float(x) for x in np.percentile(rr, [16, 84]))
                            if "ratio_err" not in e and v["sd"] and v0["sd"]:
                                e["ratio_err"] = float(e["ratio"] * math.hypot(v["sd"] / v["best"], v0["sd"] / v0["best"]))
                                e["error_model"] = "independent (quadrature)"
                            if e.get("ratio_err"):
                                e["z"] = (e["ratio"] - 1) / e["ratio_err"]
                        out.setdefault(name, {}).setdefault(k, {}).setdefault(sname, {}).setdefault(d, {})[lev] = e
    return out

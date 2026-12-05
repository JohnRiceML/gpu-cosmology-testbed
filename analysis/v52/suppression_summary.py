#!/usr/bin/env python
r"""Collects the numbers quoted in round3/suppression.md from supp3d.json / univ2d.json
(analysis/v52/suppression_clean.py) into one flat JSON for the audit:
    python -I suppression_summary.py  -> C:\cosmo-runs\analysis_v52\suppression\suppression_round3.json
"""
import json, os

D = r"C:\cosmo-runs\analysis_v52\suppression"
S3 = json.load(open(os.path.join(D, "supp3d.json"), encoding="utf-8"))
U2 = json.load(open(os.path.join(D, "univ2d.json"), encoding="utf-8"))
CDEF = {"300": {"fof": 1.0, "excl": 0.986679, "m200c": 0.819395}, "1000": {"fof": 1.0, "excl": 0.962964, "m200c": 0.809566},
        "3000": {"fof": 1.0, "excl": 0.941519, "m200c": 0.781543}}   # e3_cdef.csv (CDM window pairs; unchanged by WDM-only cleaning)
out = {"source": "analysis/v52/suppression_clean.py (supp3d.json, univ2d.json)", "L40": {}, "seeds128": {}, "univ2d": {}}
for m, M in S3["suites"]["seed42_n256_L40_v5"]["models"].items():
    e = out["L40"][m] = {"M_lim_over_Mhm": M["M_lim_over_Mhm"], "window_pairs": {k: v for k, v in M["window_pairs"].items()}}
    for vn in ("none", "L14_wdm", "L14_sym"):
        V = M["variants"][vn]
        for d in ("fof", "excl", "m200c", "incl"):
            q = V["quantiles"][d]["M50"]
            r = dict(M50=q["best"], lo=q["lo"], hi=q["hi"], publishable=q["publishable"], R50=q["best"] ** (1 / 3), R50_lo=q["lo"] ** (1 / 3),
                     R50_hi=q["hi"] ** (1 / 3), M50_over_Mlim=q["best"] / M["M_lim_over_Mhm"])
            if d in CDEF[m]:
                r["M50_over_cdef"] = q["best"] / CDEF[m][d]
            e.setdefault(vn, {})[d] = r
        e[vn]["n_wdm_groups_dropped_ge160"] = V["n_wdm_groups_dropped_ge_complete"]
        e[vn]["n_cdm_groups_dropped_ge160"] = V["n_cdm_groups_dropped_ge_complete"]
for lab, s in S3["suites"].items():
    if "_n128_L20_" not in lab and "_n256_L20_" not in lab:
        continue
    for m, M in s["models"].items():
        for vn in ("none", "L14_wdm", "L14_sym"):
            for d in ("fof", "excl", "m200c"):
                q = M["variants"][vn]["quantiles"][d]["M50"]
                out["seeds128"].setdefault(lab, {}).setdefault(m, {}).setdefault(vn, {})[d] = dict(M50=q["best"], lo=q["lo"], hi=q["hi"], publishable=q["publishable"])
for s, R in U2.items():
    if s == "meta":
        continue
    for d, T in R.items():
        for t, r in T.items():
            f = r["f_contrast"]
            out["univ2d"][f"{s}|{d}|{t}"] = dict(
                original_chi2=r["a_original"]["collapse_chi2"], original_dof=r["a_original"]["dof"], original_p=r["a_original"]["p"],
                original_beta=r["a_original"]["beta"], original_beta_err=r["a_original"]["beta_err"],
                original_p_mc_wishart100=r["e_mc_original"]["p_mc"], original_null_sd_of_z=r["e_mc_original"]["null_z_sd"],
                hartlap100_chi2=r["b_hartlap_units"]["collapse_chi2"], hartlap100_p=r["b_hartlap_units"]["p"],
                contrast_jk_hartlap100_chi2=f["jk_hartlap100"]["collapse_chi2"], contrast_jk_hartlap100_p_boot_conservative=f["jk_hartlap100"]["p_boot_conservative"],
                shrunk_lambda=f["shrunk"]["lambda_shrink"], shrunk_chi2=f["shrunk"]["collapse_chi2"], shrunk_dof=f["dof"], shrunk_p_chi2=f["shrunk"]["p_chi2"],
                shrunk_p_boot=f["boot"]["p_boot"], shrunk_beta=f["shrunk"]["beta"], shrunk_beta_boot_sd=f["boot"]["beta_boot_sd"], shrunk_z_boot=f["boot"]["z_boot"],
                diag_shrunk_p_boot=r["d_boot_calibrated"]["p_boot"])
with open(os.path.join(D, "suppression_round3.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print("wrote", os.path.join(D, "suppression_round3.json"))

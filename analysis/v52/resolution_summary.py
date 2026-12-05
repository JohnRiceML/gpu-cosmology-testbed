#!/usr/bin/env python
r"""Collect the headline numbers of the round-3 'resolution' stream into one JSON (for the audit):
C:\cosmo-runs\analysis_v52\resolution\{inner_outer_split,fsub_diag,common_haloes_split,softening_vs_seed}.json
-> resolution_summary.json.   python resolution_summary.py [--out DIR]"""
import argparse, json, os

ap = argparse.ArgumentParser(); ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52\resolution"); a = ap.parse_args()
L = lambda n: json.load(open(os.path.join(a.out, n)))
sp, fd, cm, sv = L("inner_outer_split.json"), L("fsub_diag.json"), L("common_haloes_split.json"), L("softening_vs_seed.json")
r = {"inner_outer": {}, "fsub": {}, "common_haloes": cm, "softening": {}}
for k, s in sp["summary"].items():
    g = lambda q: dict(gmean=s[q]["gmean"], lo=s[q]["gmean_lo"], hi=s[q]["gmean_hi"], mean_ln=s[q]["mean_ln"], p_sub=s[q]["p_sub"])
    r["inner_outer"][k] = dict(n_pairs=s["n_pairs"], cdm_inside_frac_clip_massweighted=s["inside_cdm_clip_pooled_massweighted"],
                               cdm_inside_frac_whole_massweighted=s["inside_cdm_whole_pooled_massweighted"],
                               cdm_inside_frac_clip_cells=s["inside_cdm_clip_cells"], wdm_inside_frac_clip_cells=s["inside_wdm_clip_cells"],
                               excl_incl_full=g("full"), excl_incl_inside_only=g("in_whole"), excl_incl_outside_only=g("out_whole"),
                               excl_incl_full_d15=g("full_d15"), inside_only_d15=g("in_whole_d15"), outside_only_d15=g("out_whole_d15"),
                               share_mean_ln_inside=s["share_of_mean_ln_inside"], share_mean_ln_inside_d15=s["share_of_mean_ln_inside_depth15"])
r["inner_outer_cells_radial"] = {f"{su}|{k}": dict(r200c_med=c["cdm_r200c_median_Mpch"], outside_wmed_r_over_r200c=c["cdm_outside_wmed_r_over_r200c"],
                                                   outside_wmed_r_Mpch=c["cdm_outside_wmed_r_Mpch"], radial=c["cdm_radial_massfrac"],
                                                   inside_clip=c["inside_frac"]["cdm_clip"], inside_clip_block16_84=c["inside_frac_cdm_clip_block16_84"])
                                 for su, cells in sp["cells"].items() for k, c in cells.items()}
r["fsub"] = dict(window=fd["window_fsub"], decomposition=fd["decomposition"], summary=fd["summary"],
                 lost_or_changed=[{k: x[k] for k in ("g128", "g256", "in_256_window", "fof128", "fof256_in128mp", "fsub05_128", "fsub05_256",
                                                     "big_sats_128", "big_sats_256", "other_256_groups", "other_256_groups_fof_in128mp")}
                                  for x in fd["match_128_to_256"] if (not x["in_256_window"]) or abs(x["fsub05_128"] - x["fsub05_256"]) > 0.01])
for m, d in sv.items():
    r["softening"][m] = {q: dict(F15_20_30_60=d["softening"][q]["values"], sd_soft=d["softening"][q]["sd"], seeds_42_46=d["seeds"][q]["values"],
                                 seed_mean=d["seeds"][q]["mean"], seed_sd=d["seeds"][q]["sd"], sd_ratio=d["sd_soft_over_sd_seed"][q],
                                 z_vs_seeds=d["z_soft_vs_seed_distribution"][q]) for q in d["seeds"]}
    r["softening"][m]["n_pairs"] = d["softening"]["n_pairs"]
json.dump(r, open(os.path.join(a.out, "resolution_summary.json"), "w"), indent=1)
print("wrote", os.path.join(a.out, "resolution_summary.json"))

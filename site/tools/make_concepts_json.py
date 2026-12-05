"""Collect the numbers behind the site's 3D concept viewers into site/assets/concepts_v52.json.

Sources (all produced by the paper's analysis, nothing recomputed here):
  - convergence triad, 128^3/L20, seeds 42 and 43: C:\\cosmo-runs\\exp-3d-triad\\results\\triad_summary.json
    (written by analysis/softening/triad_summary.py)
  - 256^3/L20 seed 43: C:\\cosmo-runs\\exp-3d-triad\\results\\s43n256_wdm3000.json (soft_pair.py);
    seed 42 at 256^3 is the paper's Table 6 value, given here as constants with their source
  - AHF VescTune 1.5 vs 1.0, five seeds pooled: C:\\cosmo-runs\\analysis_v52\\ahf_vesc10\\gap5x15|gap5x10\\finder_gap.json
    (aperture_check.py); pair statistics from run5x15.log / run5x10.log are given as constants

usage: python site/tools/make_concepts_json.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(HERE)
TRIAD = r"C:\cosmo-runs\exp-3d-triad\results"
VESC = r"C:\cosmo-runs\analysis_v52\ahf_vesc10"

ROWS = {"median": "C1 excl/FoF median", "mean": "C1 excl/FoF mean exp<ln r>", "d15": "C2 depth 15 excl/FoF median"}


def r4(x):
    return None if x is None else round(float(x), 5)


def main():
    t = json.load(open(os.path.join(TRIAD, "triad_summary.json")))
    triad = {}
    for m, rows in t.items():
        triad[m] = {}
        for key, rname in ROWS.items():
            for var, seeds in rows[rname].items():
                for s, d in seeds.items():
                    triad[m].setdefault(var, {}).setdefault(s, {})[key] = [r4(d["v"]), r4(d.get("lo")), r4(d.get("hi"))]
    n = json.load(open(os.path.join(TRIAD, "s43n256_wdm3000.json")))
    c1, c2 = n["c1"]["excl_over_fof"], n["c2"]
    d15 = c2.get("depth_R15")                    # soft_pair.py: c2[threshold] = excl/FoF statistics
    n256 = {"43": {"median": [r4(c1["ratio"]), r4(c1["lo"]), r4(c1["hi"])], "mean": [r4(c1["gmean"]), r4(c1["gmean_lo"]), r4(c1["gmean_hi"])],
                   "d15": [r4(d15["ratio"]), r4(d15["lo"]), r4(d15["hi"])] if d15 else None, "pairs": n["c1"]["n_pairs"]},
            "42": {"median": [1.066, 1.058, 1.094], "mean": [1.088, 1.071, 1.109], "d15": [1.028, None, None], "pairs": 25,
                   "source": "paper Table 6 (numbers_v52.md D3C)"}}
    ahf = {}
    for v in ("15", "10"):
        g = json.load(open(os.path.join(VESC, f"gap5x{v}", "finder_gap.json")))["gap"]["3000"]
        out = {}
        for side in ("cdm", "wdm"):
            d = g[side]
            own = {k: dict(n=o["n"], inhost=int(o["inhost_dedup"])) for k, o in d["ahf_sub_owner"].items()}
            out[side] = dict(ahf_sub=d["totals"]["ahf_sub"], sf_sub=d["totals"]["sf_sub"], n_groups=d["totals"]["n_groups"], owner=own,
                             ahf_only_central=d["totals"]["ahf_only_sf_central"])
        ahf[v] = out
    ahf["pairs"] = {"ahf15": {"median": [1.0109, 1.0075, 1.0151], "mean": 1.0371},
                    "ahf10": {"median": [1.0068, 1.0033, 1.0110], "mean": 1.0256},
                    "ours_whole": {"median": [1.0101, 1.0081, 1.0130], "mean": 1.0245, "mean_paper": "1.024"},
                    "ours_clip": {"median": [1.0126, 1.0106, 1.0167], "mean": 1.0257},
                    "ours_fof": {"median": [1.0439, 1.0373, 1.0536], "mean": 1.0745},
                    "source": "aperture_check.py, run5x15.log and run5x10.log (five seeds, 120 pairs)"}
    out = dict(note="Numbers for the 3D concept viewers; see site/tools/make_concepts_json.py for sources.",
               chaos_noise=0.03, triad=triad, n256=n256, ahf=ahf)
    p = os.path.join(SITE, "assets", "concepts_v52.json")
    json.dump(out, open(p, "w"), indent=0, separators=(",", ":"))
    print("wrote", p, os.path.getsize(p), "bytes")
    print(json.dumps(n256), "\n", json.dumps(ahf["15"]["cdm"]), "\n", json.dumps(ahf["10"]["cdm"]))


if __name__ == "__main__":
    main()

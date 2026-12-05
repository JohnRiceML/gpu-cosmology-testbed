"""Write site/assets/ahf_v52.json from the AHF cross-check outputs (paper v5.2, Section 6.7).

    python site/tools/make_ahf_json.py [--src D:/cargo-target/tmp/ahf/out]
"""
import argparse, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
KEEP = ("ratio", "lo", "hi", "gmean", "gmean_lo", "gmean_hi", "n", "p_sub")
# "sf_r200c" in the output is the whole-subhalo inside-r200c estimator (paper v5.2 after round 3, Table 8):
# only satellites centred inside r200c are subtracted, whole, as AHF does. The v5.2 particle-clipped estimator is
# aperture_check.json key "sf_r200c" and is no longer shown.
SRCKEY = {"sf_full": "sf_full", "sf_r200c": "sf_r200c_whole", "ahf": "ahf"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="D:/cargo-target/tmp/ahf/out")
    a = ap.parse_args()
    apt = json.load(open(os.path.join(a.src, "aperture_check.json")))
    cc = json.load(open(os.path.join(a.src, "ahf_crosscheck.json")))
    so = json.load(open(os.path.join(a.src, "so_agreement.json")))
    out = {"source": "paper v5.2 Section 6.7 and Table 8 (round 3: sf_r200c = whole-subhalo estimator sf_r200c_whole); aperture_check.json, ahf_crosscheck.json, so_agreement.json", "models": {}}
    for m in ("300", "1000", "3000"):
        p = apt["pooled"][m]
        row = {k: {f: p[SRCKEY[k]][f] for f in KEEP} for k in ("sf_full", "sf_r200c", "ahf")}
        row["frac_inside"] = {s: apt["per_seed"][s][m]["frac_cdm_sat_mass_inside_r200c"] for s in sorted(apt["per_seed"])}
        row["m200c_over_fof"] = {s: {"ours": cc["per_seed"][s][m]["subfind_m200c_over_fof"]["ratio"],
                                     "ahf": cc["per_seed"][s][m]["ahf_m200c_over_fof"]["ratio"]} for s in sorted(cc["per_seed"])}
        out["models"][m] = row
    out["so_cdm_s42"] = {k: so["cdm_s42"][k] for k in ("n", "median", "p16", "p84")}
    dst = os.path.join(HERE, "..", "assets", "ahf_v52.json")
    json.dump(out, open(dst, "w"), indent=1)
    print("wrote", os.path.normpath(dst))


if __name__ == "__main__":
    main()

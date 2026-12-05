#!/usr/bin/env python
r"""384^3/L40 seed 42 (paper v5.2): per-pair analyses against 256^3/L40 seed 42 on the same haloes.

Same estimators as n256_seeds.py (which is reused unchanged):
  (a) d3 field double ratios + depth_tests (add-back)      (c) common-aperture profile
  (d) satellite retained fraction (Table 7 pairs, bound and Jacobi masses)
  (e) per-halo arrays of the window central pairs, each 384^3 CDM halo matched by position to the 256^3/L40 CDM
      halo (same seed and box) and that 256^3 pair's excl/FoF double ratio (keys p256_*)
  (b) native n_min via native_nmin3d.analyse (finder run by the driver)

    python n384_L40.py smoke [--out DIR]   256^3/L40 seed 42 against the paper's Table 6 / Table 7 L40 rows
"""
import argparse, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import n256_seeds as N  # noqa: E402

R3 = r"C:\cosmo-runs\exp-3d"
REF = {"cdm": "cdm_L40", "wdm300": "wdm300_L40", "wdm1000": "wdm1000_L40", "wdm3000": "wdm3000_L40"}
# paper_v52.md Table 6 (256^3/L40): pairs, native median, mean; Table 7 L40 M_hm 300 ID-matched retained fraction
PAPER = {"wdm300": (1098, 1.000, 1.026), "wdm1000": (386, 1.022, 1.052), "wdm3000": (145, 1.047, 1.075)}
PAPER_T7 = dict(n_id=153, retained=0.780)


def ref_dirs(model):
    d = os.path.join(R3, REF[model])
    return os.path.join(d, "finder"), d


def analyse_pair(cf, csnap, wf, wsnap, model, label, out_dir, with_ref=True):
    """n256_seeds.analyse_pair with the 256^3/L40 pair of the same model as the partner; partner keys renamed p256_*."""
    r = (ref_dirs("cdm")[0], ref_dirs(model)[0]) if with_ref else None
    # write into a temporary directory, rename the partner keys there, then move each file into place with
    # os.replace (pair_*.json last), so an interrupted call never leaves a final-named file with p128 keys
    tmp = os.path.join(out_dir, f".tmp_{label}")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    s = N.analyse_pair(cf, csnap, wf, wsnap, label, tmp, r128=r)
    if with_ref:
        hp = os.path.join(tmp, f"halos_{label}.npz")
        h = dict(np.load(hp))
        h = {(k.replace("p128_", "p256_") if k.startswith("p128_") else k): v for k, v in h.items()}
        np.savez_compressed(hp, **h)
        p = s.pop("p128", None) or {}
        s["p256"] = {k.replace("128", "256ref").replace("_256_same", "_384_same"): v for k, v in p.items()}
        # gmean_256_same (this 384^3 run) -> gmean_384_same; gmean_128_same (the partner) -> gmean_256ref_same
        json.dump(s, open(os.path.join(tmp, f"pair_{label}.json"), "w"), indent=1)
    for f in (f"pair_{label}.npz", f"halos_{label}.npz", f"pair_{label}.json"):
        os.replace(os.path.join(tmp, f), os.path.join(out_dir, f))
    os.rmdir(tmp)
    return s


def pair_done(out_dir, label, with_ref=True):
    """True when pair_{label}.json is complete (written last, with the p256 partner block)."""
    p = os.path.join(out_dir, f"pair_{label}.json")
    if not os.path.exists(p):
        return False
    try:
        return (not with_ref) or "p256" in json.load(open(p))
    except ValueError:
        return False


def smoke(out_dir):
    """256^3/L40 seed 42 (existing): Table 6 pairs/median/mean for the three models and Table 7 L40 M_hm 300."""
    os.makedirs(out_dir, exist_ok=True)
    cf, cs = ref_dirs("cdm")
    ok = True
    for m, (n, med, mean) in PAPER.items():
        wf, ws = ref_dirs(m)
        s = N.analyse_pair(cf, cs, wf, ws, f"{m}_L40ref", out_dir, r128=None)
        e = s["field"]["excl_over_fof"]
        d15 = s["depth"].get("depth_R15", {})
        good = s["n_pairs"] == n and abs(e["ratio"] - med) <= 6e-4 and abs(e["gmean"] - mean) <= 6e-4   # paper: 3 decimals
        ok &= good
        print(f"smoke L40 {m}: pairs {s['n_pairs']} (paper {n}) median {e['ratio']:.4f} (paper {med}) mean {e['gmean']:.4f} (paper {mean}) "
              f"depth15 {d15.get('ratio', float('nan')):.4f}/{d15.get('gmean', float('nan')):.4f} m200c/fof {s['field']['m200c_over_fof']['ratio']:.3f} "
              f"aperture whole {s['aperture']['ap_whole']['mean']:.4f} -> {'OK' if good else 'MISMATCH'}", flush=True)
    wf, ws = ref_dirs("wdm300")
    t = N.analyse_sats(cf, cs, wf, ws, "wdm300_L40ref", out_dir)
    t7 = t["table7_retained_ids_only"]
    good = t7.get("n") == PAPER_T7["n_id"] and abs(t7.get("ratio") - PAPER_T7["retained"]) <= 6e-4
    ok &= good
    print(f"smoke L40 satellites M_hm 300: ID pairs {t7.get('n')} (paper 153) retained {t7.get('ratio'):.4f} (paper 0.780); "
          f"t3 ID bound {t['ID']['bound'].get('median')} rJ {t['ID']['rJ'].get('median')} rJbg {t['ID']['rJbg'].get('median')} -> "
          f"{'OK' if good else 'MISMATCH'}", flush=True)
    print("SMOKE_OK" if ok else "SMOKE_FAIL", flush=True)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("smoke",))
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52\n384_L40\smoke_L40ref")
    a = ap.parse_args()
    sys.exit(0 if smoke(a.out) else 1)

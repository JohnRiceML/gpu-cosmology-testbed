#!/usr/bin/env python
r"""Summarise the softening test: key paper statistics for one seed (default 42) at eps = (L/n)/F, F = 15, 20, 30, 60.

    python soft_summary.py [--res C:\cosmo-runs\exp-3d-soft\results]
Writes soft_summary.txt and soft_summary.json next to the results.
"""
import argparse, glob, json, os

F_ORDER = (15, 20, 30, 60)
ROWS = [
    ("C1 excl/FoF median", lambda r: r["c1"]["excl_over_fof"], "ratio"),
    ("C1 excl/FoF mean exp<ln r>", lambda r: r["c1"]["excl_over_fof"], "gmean"),
    ("C1 p_sub (pairs with subtracted substructure)", lambda r: r["c1"]["excl_over_fof"], "p_sub"),
    ("C1 incl/FoF median", lambda r: r["c1"]["incl_over_fof"], "ratio"),
    ("C1 M200c/FoF median", lambda r: r["c1"]["m200c_over_fof"], "ratio"),
    ("C2 depth 15 excl/FoF median", lambda r: r["c2"].get("depth_R15", {}), "ratio"),
    ("C2 depth 15 excl/FoF mean", lambda r: r["c2"].get("depth_R15", {}), "gmean"),
    ("C4 c_W/c_C (half-mass radius)", lambda r: r["c4"].get("shift_c_nfw_rhalf", {}), "ratio"),
    ("C4 c_W/c_C (Vmax/V200)", lambda r: r["c4"].get("shift_c_nfw_vmax", {}), "ratio"),
]


def get(d, k):
    v = d.get(k) if isinstance(d, dict) else None
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=r"C:\cosmo-runs\exp-3d-soft\results")
    ap.add_argument("--seed", type=int, default=42, help="42 reads eps*_wdm*.json; others read s{seed}eps*_wdm*.json")
    a = ap.parse_args()
    pre = "" if a.seed == 42 else f"s{a.seed}"
    R = {}
    for p in glob.glob(os.path.join(a.res, pre + "eps*_wdm*.json")):
        r = json.load(open(p))
        F = int(os.path.basename(p)[len(pre):].split("_")[0][3:])
        m = r["label"].split("wdm")[1]
        R.setdefault(m, {})[F] = r
    out, lines = {}, [f"Softening test, seed {a.seed}, 128^3/L20. Columns: eps = (L/n)/F. Brackets: 16-84% interval.", ""]
    for m in sorted(R, key=int):
        lines.append(f"M_hm = {m} particles")
        Fs = [F for F in F_ORDER if F in R[m]]
        lines.append("  " + " " * 46 + "".join(f"{'F=' + str(F):>26}" for F in Fs))
        lines.append("  " + f"{'pairs (C1 window)':46s}" + "".join(f"{R[m][F]['c1']['n_pairs']:>26d}" for F in Fs))
        lines.append("  " + f"{'subhaloes CDM / WDM':46s}" + "".join(f"{str(R[m][F]['n_subs']['cdm']) + ' / ' + str(R[m][F]['n_subs']['wdm']):>26}" for F in Fs))
        out[m] = {}
        for name, fn, fld in ROWS:
            cells = []
            for F in Fs:
                d = fn(R[m][F])
                v = get(d, fld)
                lo = get(d, "lo" if fld == "ratio" else ("gmean_lo" if fld == "gmean" else "p_sub_lo"))
                hi = get(d, "hi" if fld == "ratio" else ("gmean_hi" if fld == "gmean" else "p_sub_hi"))
                out[m].setdefault(name, {})[F] = dict(v=v, lo=lo, hi=hi)
                cells.append("n/a" if v is None else (f"{v:.3f} [{lo:.3f},{hi:.3f}]" if lo is not None and hi is not None else f"{v:.3f}"))
            lines.append("  " + f"{name:46s}" + "".join(f"{c:>26}" for c in cells))
        lines.append("")
    txt = "\n".join(lines)
    open(os.path.join(a.res, pre + "soft_summary.txt"), "w").write(txt + "\n")
    json.dump(out, open(os.path.join(a.res, pre + "soft_summary.json"), "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()

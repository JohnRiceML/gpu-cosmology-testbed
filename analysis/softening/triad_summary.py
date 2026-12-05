#!/usr/bin/env python
r"""Summarise the 3D convergence triad (paper v5.2, referee R2): production settings against eps/2,
eta/2 and a 4n PM mesh, seeds 42 and 43, 128^3/L20. Same statistics as soft_summary.py.

    python triad_summary.py [--soft C:\cosmo-runs\exp-3d-soft\results] [--triad C:\cosmo-runs\exp-3d-triad\results]
Baselines: eps30_* (seed 42, production) and s43eps30_* (seed 43, rerun at production settings).
eps/2 = the softening test's F = 60 runs. Writes triad_summary.{txt,json} into --triad.
"""
import argparse, json, os
from soft_summary import ROWS, get

VARIANTS = [("production", "soft", "{p}eps30_wdm{m}"), ("eps/2", "soft", "{p}eps60_wdm{m}"),
            ("eta/2", "triad", "s{s}eta2_wdm{m}"), ("mesh 4n", "triad", "s{s}mesh4n_wdm{m}")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soft", default=r"C:\cosmo-runs\exp-3d-soft\results")
    ap.add_argument("--triad", default=r"C:\cosmo-runs\exp-3d-triad\results")
    a = ap.parse_args()
    dirs = dict(soft=a.soft, triad=a.triad)
    out, lines = {}, ["3D convergence triad, 128^3/L20. Cells: seed 42 / seed 43. Brackets omitted; see the JSON for 16-84% intervals.", ""]
    for m in ("300", "1000", "3000"):
        lines.append(f"M_hm = {m} particles")
        R = {}
        for name, d, pat in VARIANTS:
            for s in (42, 43):
                f = os.path.join(dirs[d], pat.format(p="" if s == 42 else "s43", s=s, m=m) + ".json")
                if os.path.exists(f):
                    R[(name, s)] = json.load(open(f))
        lines.append("  " + " " * 34 + "".join(f"{v[0]:>18}" for v in VARIANTS))
        cell = lambda name, fn: " / ".join(fn(R[(name, s)]) if (name, s) in R else "-" for s in (42, 43))
        lines.append("  " + f"{'pairs':34s}" + "".join(f"{cell(v[0], lambda r: str(r['c1']['n_pairs'])):>18}" for v in VARIANTS))
        out[m] = {}
        for rname, fn, fld in ROWS:
            def fmt(r):
                v = get(fn(r), fld)
                return "n/a" if v is None else f"{v:.3f}"
            for v in VARIANTS:
                for s in (42, 43):
                    if (v[0], s) in R:
                        d = fn(R[(v[0], s)])
                        lo = get(d, "lo" if fld == "ratio" else ("gmean_lo" if fld == "gmean" else "p_sub_lo"))
                        hi = get(d, "hi" if fld == "ratio" else ("gmean_hi" if fld == "gmean" else "p_sub_hi"))
                        out[m].setdefault(rname, {}).setdefault(v[0], {})[s] = dict(v=get(d, fld), lo=lo, hi=hi)
            lines.append("  " + f"{rname[:34]:34s}" + "".join(f"{cell(v[0], fmt):>18}" for v in VARIANTS))
        lines.append("")
    txt = "\n".join(lines)
    open(os.path.join(a.triad, "triad_summary.txt"), "w").write(txt + "\n")
    json.dump(out, open(os.path.join(a.triad, "triad_summary.json"), "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()

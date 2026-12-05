#!/usr/bin/env python
r"""Early-epoch P(k) check of the 3D runs (paper v5.2, referee R2): does the measured power follow
linear theory (and Halofit evaluated at that epoch) at a = 0.1-0.3, before box effects and
nonlinear collapse dominate?

Uses only the P(k) files the runs already wrote (pk_a*.csv: CIC-deconvolved p_meas, the code's own
p_lin(k) D(a)^2 for the run's model, and the Poisson shot level V/N). No new simulation.

  * P/P_lin in k bands, for CDM seeds 42-46 (128^3/L20), 256^3/L40 and 256^3/L20.
    Shown raw and with V/N subtracted: at early times the particles are still close to the
    lattice, whose discreteness noise is far below V/N, so the truth lies between the two.
  * P/Halofit(a): Takahashi et al. (2012) with Omega_m(a), Omega_L(a), applied to the code's
    linear spectrum at that epoch (D(a)^2 taken from the csv's p_lin ratio, i.e. the code's growth).
  * WDM/CDM measured P ratio against the linear T_WDM^2 (from the csv p_lin columns), per seed.

    python early_pk.py [--root C:\cosmo-runs\exp-3d] [--out C:\cosmo-runs\analysis_v52\early_pk]
"""
import argparse, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "clustering"))
import clustering_check as cc  # noqa: E402

AS = ["0.0156", "0.1000", "0.1250", "0.1562", "0.1951", "0.3047", "1.0000"]
BANDS = [(0.3, 1.0), (1.0, 3.0), (3.0, 10.0)]


def read(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    return d["k_h_per_mpc"], d["p_meas"], d["p_shot"], d["p_lin"], d["n_modes"]


def halofit_at(a, k, d2):
    """Halofit at scale factor a. The linear spectrum is tabulated before Omega_m is switched to
    Omega_m(a), which must only enter Halofit's own coefficients, not the transfer function."""
    lnp = np.log(cc.p_lin(cc.KG) * d2)
    plin_a_fn = lambda kk: np.exp(np.interp(np.log(kk), cc.LNK, lnp))
    om_a = cc.P["om"] / (cc.P["om"] + cc.P["ol"] * a ** 3)
    saved = dict(cc.P)
    try:
        cc.P["om"], cc.P["ol"] = om_a, 1 - om_a
        return cc.halofit(k, plin_a_fn)[0]
    finally:
        cc.P.clear(); cc.P.update(saved)


def band_mean(k, v, w, lo, hi):
    s = (k >= lo) & (k < hi) & np.isfinite(v)
    return float(np.sum(v[s] * w[s]) / np.sum(w[s])) if s.any() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\cosmo-runs\exp-3d")
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52\early_pk")
    a_ = ap.parse_args()
    os.makedirs(a_.out, exist_ok=True)
    runs = {f"cdm_s{s}": 20.0 for s in range(42, 47)}
    runs.update({"cdm_L40": 40.0, "cdm_n256_v5": 20.0})
    res = {"bands": BANDS, "epochs": AS, "cdm": {}, "wdm_over_cdm": {}}
    lines = []
    for r, L in runs.items():
        k1, _, _, pl1, _ = read(os.path.join(a_.root, r, "pk_a1.0000.csv"))
        res["cdm"][r] = {}
        for a in AS:
            f = os.path.join(a_.root, r, f"pk_a{a}.csv")
            if not os.path.exists(f):
                continue
            k, pm, ps, pl, nm = read(f)
            d2 = float(np.median(pl / pl1)) if len(pl) == len(pl1) else float(np.median(pl[:5] / pl1[:5]))
            # the code's p_lin and the python p_lin agree to 1e-6 (clustering_check_v52.md)
            hf = halofit_at(float(a), k, d2)
            knyq_half = 0.5 * math.pi * (128 if "s4" in r else 256) / L
            ok = k <= knyq_half
            row = {}
            for lo, hi in BANDS:
                if lo >= knyq_half:
                    continue
                kk, w = k[ok], nm[ok]
                row[f"{lo}-{hi}"] = dict(raw_over_lin=band_mean(kk, pm[ok] / pl[ok], w, lo, hi),
                                         sub_over_lin=band_mean(kk, (pm[ok] - ps[ok]) / pl[ok], w, lo, hi),
                                         raw_over_hf=band_mean(kk, pm[ok] / hf[ok], w, lo, hi),
                                         sub_over_hf=band_mean(kk, (pm[ok] - ps[ok]) / hf[ok], w, lo, hi),
                                         hf_over_lin=band_mean(kk, hf[ok] / pl[ok], w, lo, hi))
            res["cdm"][r][a] = dict(D2=d2, bands=row)
    # WDM/CDM against linear T^2 at early times, seeds 42-46 (128^3/L20)
    for m in (300, 1000, 3000):
        res["wdm_over_cdm"][str(m)] = {}
        for a in AS:
            per = []
            for s in range(42, 47):
                fc = os.path.join(a_.root, f"cdm_s{s}", f"pk_a{a}.csv")
                fw = os.path.join(a_.root, f"wdm{m}_s{s}", f"pk_a{a}.csv")
                if not (os.path.exists(fc) and os.path.exists(fw)):
                    continue
                kc, pc, psc, plc, nmc = read(fc)
                kw, pw, psw, plw, _ = read(fw)
                ok = kc <= 0.5 * math.pi * 128 / 20
                ratio = pw / pc            # raw: near-lattice early distributions have far less than V/N noise
                t2 = plw / plc
                ok = ok & (t2 > 0.05)      # where the linear suppression is not yet extreme
                per.append({f"{lo}-{hi}": band_mean(kc[ok], (ratio / t2)[ok], nmc[ok], lo, hi) for lo, hi in BANDS})
            if per:
                res["wdm_over_cdm"][str(m)][a] = {b: dict(mean=float(np.mean([p[b] for p in per])),
                                                          sd=float(np.std([p[b] for p in per], ddof=1)))
                                                  for b in per[0] if all(p[b] is not None for p in per)}
    json.dump(res, open(os.path.join(a_.out, "early_pk.json"), "w"), indent=1)
    # report
    lines.append("Early-epoch P(k) check (measured / linear and / Halofit(a)); band means weighted by modes,")
    lines.append("k <= half the particle Nyquist. raw = no shot subtraction, sub = V/N subtracted.\n")
    for a in AS:
        lines.append(f"a = {a}")
        for r in runs:
            e = res["cdm"][r].get(a)
            if not e:
                continue
            cells = []
            for b, v in e["bands"].items():
                cells.append(f"k {b}: lin raw {v['raw_over_lin']:.3f} sub {v['sub_over_lin']:.3f} | HF raw {v['raw_over_hf']:.3f} sub {v['sub_over_hf']:.3f} (HF/lin {v['hf_over_lin']:.3f})")
            lines.append(f"  {r:12s} " + "\n               ".join(cells))
        lines.append("")
    lines.append("WDM/CDM measured raw P ratio divided by linear T^2, bins with T^2 > 0.05 (5 seeds, mean +- sd)")
    for m, d in res["wdm_over_cdm"].items():
        for a, v in d.items():
            lines.append(f"  M_hm {m:>4s} a {a}: " + "  ".join(f"k {b}: {x['mean']:.3f}+-{x['sd']:.3f}" for b, x in v.items()))
    txt = "\n".join(lines)
    open(os.path.join(a_.out, "early_pk.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

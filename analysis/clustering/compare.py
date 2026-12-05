#!/usr/bin/env python
r"""Compare the measured a = 1 clustering (clustering_check.py caches) with predictions.
Writes clustering_report.txt, clustering_results.json and clustering_fig.png to --out.

    python compare.py [--out C:\cosmo-runs\analysis_clustering]
"""
import argparse, json, math, os, re
import numpy as np
import clustering_check as C

MODELS = ("cdm", "wdm300", "wdm1000", "wdm3000")


def load(out):
    runs = json.load(open(os.path.join(out, "runs.json")))["runs"]
    M = {}
    for r in runs:
        z = np.load(os.path.join(out, f"meas_{r}.npz"))
        M[r] = dict(k=z["k"], p=z["p"], xr=z["xr"], xd=z["xd"], L=float(z["L"]), alpha=float(z["alpha"]))
    return M


def xi_meas(m):
    kf = 2 * math.pi / m["L"]
    good = m["p"] > 0
    return C.xi_hankel(m["k"][good], m["p"][good], kf, m["k"][good].max())


def xi_pred(pfn, L, kmax):
    kk = np.exp(np.linspace(math.log(1e-3), math.log(1e3), 4000))
    return C.xi_hankel(kk, pfn(kk), 2 * math.pi / L, kmax)


def stats(arrs):
    a = np.array(arrs)
    return a.mean(0), (a.std(0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_clustering")
    a = ap.parse_args()
    M = load(a.out)
    seeds = sorted({re.search(r"_s(\d+)$", r).group(1) for r in M if re.search(r"_s\d+$", r)})
    R, lines = {}, []
    P = lambda s: lines.append(s)
    kref = M[f"cdm_s{seeds[0]}"]["k"]
    kmax20 = M[f"cdm_s{seeds[0]}"]["k"].max()
    hf_c, par = C.halofit(kref, C.p_lin)
    R["halofit_params"] = par
    P("Clustering check at a = 1 (z = 0). Cosmology: flat LCDM Om 0.3, Ob 0.045, h 0.7, s8 0.8, ns 0.965, EH98 no-wiggle.")
    P(f"Halofit (Takahashi 2012): k_sigma = {par['ksigma']:.3f} h/Mpc, n_eff = {par['neff']:.3f}, C = {par['C']:.3f}.")
    P(f"Box L20 fundamental k_f = {2*math.pi/20:.3f} h/Mpc; L40 k_f = {2*math.pi/40:.3f} h/Mpc. Mean interparticle spacing 0.156 h^-1 Mpc (both); softening 0.0052 h^-1 Mpc.")
    P("")

    # ---------------- 1. CDM P(k): seeds, L40, Halofit
    pc = [M[f"cdm_s{s}"]["p"] for s in seeds]
    pc_m, pc_sd = stats(pc)
    pl40 = M.get("cdm_L40")
    P("1. CDM P(k) / Halofit (L20: mean over %d seeds +- seed sd; L40: one seed, interpolated to the L20 k)" % len(seeds))
    P("   k [h/Mpc]   P_L20/HF          P_L40/HF   P_L40/P_L20   P_L20/P_lin")
    rows = []
    for i, k in enumerate(kref):
        r20 = pc_m[i] / hf_c[i]
        e20 = pc_sd[i] / hf_c[i]
        r40 = float("nan")
        if pl40 is not None:
            p40 = math.exp(np.interp(math.log(k), np.log(pl40["k"]), np.log(np.maximum(pl40["p"], 1e-30)), left=np.nan, right=np.nan))
            r40 = p40 / hf_c[i]
        rows.append(dict(k=float(k), r20=float(r20), e20=float(e20), r40=float(r40), lin=float(pc_m[i] / C.p_lin(k))))
        P(f"   {k:9.3f}   {r20:6.3f} +- {e20:5.3f}   {r40:8.3f}   {r40 / r20:9.3f}   {pc_m[i] / C.p_lin(k):9.3f}")
    R["cdm_pk"] = rows
    P("")

    # ---------------- 2. xi(r)
    xm = [xi_meas(M[f"cdm_s{s}"]) for s in seeds]
    xm_m, xm_sd = stats(xm)
    xh = xi_pred(lambda k: C.halofit(k, C.p_lin)[0], 20.0, kmax20)
    xl = xi_pred(C.p_lin, 20.0, kmax20)
    x40 = xi_meas(pl40) if pl40 is not None else None
    xh40 = xi_pred(lambda k: C.halofit(k, C.p_lin)[0], 40.0, pl40["k"].max()) if pl40 is not None else None
    P("2. CDM xi(r) from P(k) (Hankel; prediction transformed with the same k range and damping k_d = %g h/Mpc)" % C.KD)
    P("   r [h^-1 Mpc]  xi_L20 (+-sd)        xi_HF(L20 k-range)  ratio      xi_lin     | xi_L40   xi_HF(L40)  ratio")
    xrows = []
    for i, r in enumerate(C.RG):
        if i % 4:
            continue
        line = f"   {r:8.3f}   {xm_m[i]:10.4g} +- {xm_sd[i]:8.3g}   {xh[i]:10.4g}   {xm_m[i] / xh[i]:7.3f}   {xl[i]:9.4g}"
        if x40 is not None:
            line += f"   | {x40[i]:9.4g} {xh40[i]:9.4g}  {x40[i] / xh40[i]:6.3f}"
        P(line)
    for i, r in enumerate(C.RG):
        xrows.append(dict(r=float(r), xi20=float(xm_m[i]), xi20_sd=float(xm_sd[i]), xi_hf20=float(xh[i]), xi_lin20=float(xl[i]),
                          xi40=float(x40[i]) if x40 is not None else None, xi_hf40=float(xh40[i]) if xh40 is not None else None))
    R["cdm_xi"] = xrows
    # direct xi vs Hankel consistency (seed mean)
    xd = np.array([M[f"cdm_s{s}"]["xd"] for s in seeds]).mean(0)
    xr = M[f"cdm_s{seeds[0]}"]["xr"]
    xhk = np.interp(np.log(xr), np.log(C.RG), np.mean(xm, 0))
    P("   consistency, direct grid xi / Hankel xi (seed mean), r >= 3 cells:")
    P("   " + "  ".join(f"r={r:.2f}:{d / h:.3f}" for r, d, h in zip(xr[::3], xd[::3], xhk[::3]) if r < 3.0))
    R["xi_direct_over_hankel"] = [dict(r=float(r), ratio=float(d / h)) for r, d, h in zip(xr, xd, xhk) if r < 3.0]
    P("")

    # ---------------- 3. WDM / CDM ratios
    P("3. WDM/CDM P(k) ratio (same phases; mean over seeds +- sd) vs linear T^2, Halofit(P_W,lin)/Halofit(P_C,lin) and Viel et al. 2012 fit")
    R["ratios"] = {}
    for mname in MODELS[1:]:
        alpha = M[f"{mname}_s{seeds[0]}"]["alpha"]
        mkev = C.m_wdm_kev(alpha)
        rat = [M[f"{mname}_s{s}"]["p"] / M[f"cdm_s{s}"]["p"] for s in seeds]
        rm, rsd = stats(rat)
        hfw = C.halofit(kref, lambda k: C.p_lin(k, alpha))[0] / hf_c
        v12 = C.viel12_ratio(kref, mkev)
        lin = C.t_wdm(alpha, kref) ** 2
        khm = (C.p_lin(1.0) and None)
        P(f"   {mname}: alpha = {alpha:.4f} h^-1 Mpc, m_WDM = {mkev:.3f} keV (Viel 2012 fit calibrated for m >= 0.5 keV, k <= 10 h/Mpc)")
        P("     k [h/Mpc]   meas (+-sd)        lin T^2    HF_W/HF_C   Viel12    meas/Viel12")
        rr = []
        for i, k in enumerate(kref):
            rr.append(dict(k=float(k), meas=float(rm[i]), sd=float(rsd[i]), lin=float(lin[i]), hf=float(hfw[i]), viel12=float(v12[i])))
            if i % 2 == 0:
                P(f"     {k:9.3f}   {rm[i]:6.3f} +- {rsd[i]:5.3f}   {lin[i]:8.3f}   {hfw[i]:8.3f}   {v12[i]:7.3f}   {rm[i] / v12[i]:8.3f}")
        # L40
        if f"{mname}_L40" in M:
            r40 = M[f"{mname}_L40"]["p"] / M["cdm_L40"]["p"]
            k40 = M["cdm_L40"]["k"]
            v40 = C.viel12_ratio(k40, mkev)
            sel = (k40 > 1) & (k40 < 10)
            P(f"     L40 single seed, 1 < k < 10: mean |meas/Viel12 - 1| = {np.mean(np.abs(r40[sel] / v40[sel] - 1)):.3f}")
            rr_40 = [dict(k=float(k), meas=float(x)) for k, x in zip(k40, r40)]
        else:
            rr_40 = []
        sel = (kref > 1) & (kref <= 10)
        P(f"     L20, 1 < k <= 10: mean meas/Viel12 = {np.mean(rm[sel] / v12[sel]):.3f}, range {np.min(rm[sel] / v12[sel]):.3f}-{np.max(rm[sel] / v12[sel]):.3f}")
        # xi ratio at a few r
        xw = np.mean([xi_meas(M[f"{mname}_s{s}"]) for s in seeds], 0)
        P("     xi_WDM/xi_CDM: " + "  ".join(f"r={r:.2f}:{w / c:.3f}" for r, w, c in list(zip(C.RG, xw, xm_m))[::6]))
        R["ratios"][mname] = dict(alpha=alpha, m_kev=mkev, pk=rr, pk_L40=rr_40,
                                  xi=[dict(r=float(r), ratio=float(w / c)) for r, w, c in zip(C.RG, xw, xm_m)])
    json.dump(R, open(os.path.join(a.out, "clustering_results.json"), "w"), indent=1)
    open(os.path.join(a.out, "clustering_report.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    a0 = ax[0, 0]
    d2 = lambda k, p: k ** 3 * p / (2 * math.pi ** 2)
    a0.fill_between(kref, d2(kref, pc_m - pc_sd), d2(kref, pc_m + pc_sd), color="C0", alpha=0.25, lw=0)
    a0.loglog(kref, d2(kref, pc_m), "C0-", label="CDM, L20, 5 seeds")
    if pl40 is not None:
        a0.loglog(pl40["k"], d2(pl40["k"], pl40["p"]), "C2--", label="CDM, L40, seed 42")
    kk = np.exp(np.linspace(math.log(0.1), math.log(300), 300))
    a0.loglog(kk, d2(kk, C.halofit(kk, C.p_lin)[0]), "k-", lw=1, label="Halofit (Takahashi 2012)")
    a0.loglog(kk, d2(kk, C.p_lin(kk)), "k:", lw=1, label="linear")
    a0.axvline(math.pi / 0.15625, color="0.6", lw=0.8, ls="-.")
    a0.text(math.pi / 0.15625 * 1.05, 0.2, "particle Nyquist", fontsize=8, color="0.4", rotation=90)
    a0.set_xlabel("k [h/Mpc]"); a0.set_ylabel(r"$\Delta^2(k)$"); a0.set_title("CDM power, z = 0"); a0.legend(fontsize=8)
    a1 = ax[0, 1]
    a1.fill_between(kref, (pc_m - pc_sd) / hf_c, (pc_m + pc_sd) / hf_c, color="C0", alpha=0.25, lw=0)
    a1.semilogx(kref, pc_m / hf_c, "C0-", label="L20 / Halofit")
    if pl40 is not None:
        a1.semilogx(pl40["k"], pl40["p"] / C.halofit(pl40["k"], C.p_lin)[0], "C2--", label="L40 / Halofit")
    a1.axhline(1, color="k", lw=0.8); a1.set_ylim(0, 1.5)
    a1.set_xlabel("k [h/Mpc]"); a1.set_ylabel("measured / Halofit"); a1.set_title("Ratio to Halofit"); a1.legend(fontsize=8)
    a2 = ax[1, 0]
    a2.fill_between(C.RG, xm_m - xm_sd, xm_m + xm_sd, color="C0", alpha=0.25, lw=0)
    a2.loglog(C.RG, xm_m, "C0-", label="CDM, L20, 5 seeds")
    a2.loglog(C.RG, xh, "k-", lw=1, label="Halofit, same k range")
    if x40 is not None:
        a2.loglog(C.RG, np.where(x40 > 0, x40, np.nan), "C2--", label="CDM, L40")
        a2.loglog(C.RG, xh40, "k--", lw=1, label="Halofit, L40 k range")
    a2.set_xlabel(r"r [$h^{-1}$Mpc]"); a2.set_ylabel(r"$\xi(r)$"); a2.set_title("Correlation function"); a2.legend(fontsize=8)
    a3 = ax[1, 1]
    for j, mname in enumerate(MODELS[1:]):
        d = R["ratios"][mname]
        k_ = np.array([x["k"] for x in d["pk"]]); m_ = np.array([x["meas"] for x in d["pk"]]); s_ = np.array([x["sd"] for x in d["pk"]])
        a3.fill_between(k_, m_ - s_, m_ + s_, color=f"C{j + 1}", alpha=0.2, lw=0)
        a3.semilogx(k_, m_, f"C{j + 1}-", label=f"{mname} ({d['m_kev']:.2f} keV) measured")
        a3.semilogx(k_, C.viel12_ratio(k_, d["m_kev"]), f"C{j + 1}--", lw=1)
        a3.semilogx(k_, C.t_wdm(d["alpha"], k_) ** 2, f"C{j + 1}:", lw=1)
    a3.axvline(10, color="0.6", lw=0.8, ls="-.")
    a3.set_ylim(0, 1.1); a3.set_xlabel("k [h/Mpc]"); a3.set_ylabel(r"$P_{\rm WDM}/P_{\rm CDM}$")
    a3.set_title("WDM/CDM: measured (solid), Viel+12 (dashed), linear (dotted)", fontsize=9); a3.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "clustering_fig.png"), dpi=130)
    print("wrote", os.path.join(a.out, "clustering_fig.png"))


if __name__ == "__main__":
    main()

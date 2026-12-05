#!/usr/bin/env python
r"""Box-size test of the CDM P(k) deficit: measured P/Halofit and P/linear in 20, 40, 80 and
200 h^-1 Mpc boxes (all 128^3 except L40 at 256^3; seed 42), same measurement as clustering_check.py.

    python bigbox.py [--big D:\cosmo-runs\exp-3d-bigbox] [--out C:\cosmo-runs\analysis_clustering]
"""
import argparse, json, math, os
import numpy as np
import clustering_check as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", default=r"D:\cosmo-runs\exp-3d-bigbox")
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_clustering")
    a = ap.parse_args()
    runs = {}
    for name, path in (("L20 (128^3, 5 seeds)", None), ("L40 (256^3)", os.path.join(a.out, "meas_cdm_L40.npz")),
                       ("L80 (128^3)", os.path.join(a.big, "cdm_L80_s42")), ("L200 (128^3)", os.path.join(a.big, "cdm_L200_s42"))):
        if path is None:
            ps = [np.load(os.path.join(a.out, f"meas_cdm_s{s}.npz")) for s in range(42, 47)]
            runs[name] = dict(k=ps[0]["k"], p=np.mean([p["p"] for p in ps], 0), L=20.0, n=128)
        elif path.endswith(".npz"):
            z = np.load(path)
            runs[name] = dict(k=z["k"], p=z["p"], L=40.0, n=256)
        else:
            meta = json.load(open(os.path.join(path, "snap_a1.0000.json")))
            k, p, _, n = C.measure(os.path.join(path, "snap_a1.0000.bin"), meta["box"])
            runs[name] = dict(k=k, p=p, L=meta["box"], n=meta["n_side"])
    lines = ["CDM P(k) box-size test at z = 0, seed 42 (L20: mean of 5 seeds). Ratios to Halofit (Takahashi 2012) and to linear theory.",
             "Only k below half the particle Nyquist wavenumber (pi n / L / 2) is listed for each box.", ""]
    res = {}
    for name, r in runs.items():
        hf, _ = C.halofit(r["k"], C.p_lin)
        kpn = math.pi * r["n"] / r["L"]
        lines.append(f"{name}: k_f = {2 * math.pi / r['L']:.4f} h/Mpc, particle Nyquist {kpn:.2f} h/Mpc, m_p = {0.3 * C.RHO_CRIT * r['L'] ** 3 / r['n'] ** 3:.2e} Msun/h")
        lines.append("   k [h/Mpc]   P/Halofit   P/linear")
        sel = r["k"] < 0.5 * kpn
        rows = []
        for k, p, h in zip(r["k"][sel], r["p"][sel], hf[sel]):
            rows.append(dict(k=float(k), p_over_hf=float(p / h), p_over_lin=float(p / C.p_lin(k))))
            lines.append(f"   {k:9.4f}   {p / h:8.3f}   {p / C.p_lin(k):8.3f}")
        res[name] = rows
        lines.append("")
    open(os.path.join(a.out, "bigbox_report.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(res, open(os.path.join(a.out, "bigbox_results.json"), "w"), indent=1)
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for j, (name, r) in enumerate(runs.items()):
        kpn = math.pi * r["n"] / r["L"]
        hf, _ = C.halofit(r["k"], C.p_lin)
        sel = r["k"] < 2 * kpn
        ax[0].semilogx(r["k"][sel], r["p"][sel] / hf[sel], f"C{j}-", label=name)
        ax[0].axvline(0.5 * kpn, color=f"C{j}", lw=0.6, ls=":")
        ax[1].loglog(r["k"][sel], r["k"][sel] ** 3 * r["p"][sel] / (2 * math.pi ** 2), f"C{j}-", label=name)
    kk = np.exp(np.linspace(math.log(0.02), math.log(100), 300))
    ax[1].loglog(kk, kk ** 3 * C.halofit(kk, C.p_lin)[0] / (2 * math.pi ** 2), "k-", lw=1, label="Halofit")
    ax[1].loglog(kk, kk ** 3 * C.p_lin(kk) / (2 * math.pi ** 2), "k:", lw=1, label="linear")
    ax[0].axhline(1, color="k", lw=0.8); ax[0].set_ylim(0, 1.6)
    ax[0].set_xlabel("k [h/Mpc]"); ax[0].set_ylabel("measured / Halofit"); ax[0].set_title("Box-size test (dotted: half particle Nyquist)")
    ax[1].set_xlabel("k [h/Mpc]"); ax[1].set_ylabel(r"$\Delta^2(k)$"); ax[1].set_title("CDM power, z = 0")
    for x in ax:
        x.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "bigbox_fig.png"), dpi=130)
    print("wrote", os.path.join(a.out, "bigbox_fig.png"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
r"""Round 5 (referee R1 issue 1, v52d): like-for-like AHF column of Table 8.

aperture_check.ahf_cin keeps only AHF direct subhaloes whose centre lies inside the host's r200c, with r200c
reconstructed from the host's bound mass Mhalo. This script repeats the native 'ahf' and 'ahf_cin' estimators
on the same FoF-window pairs and adds
  ahf_cin_rvir        the same centre cut with AHF's own Rhalo column (read from the existing *.AHF_halos files);
  ahf_cin_inhost_x15  centre inside r200c AND >= 1.5 T of the subhalo's particles inside the host (combined variant),
at native depth and at depths 15 and 5. AHF is NOT run: only its existing outputs are read.

    python ahf_cin_rvir.py [--ahf D:\cargo-target\tmp\ahf\npz] [--halos D:\cargo-target\tmp\ahf\work] [--root3d C:\cosmo-runs\exp-3d]
"""
import argparse, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ahf"))
import ahf_crosscheck as X  # noqa: E402
import aperture_check as AC_  # noqa: E402
from v51lib import d3, estimators as es  # noqa: E402
from v3dlib import io as io3  # noqa: E402

RUNS = os.environ.get("COSMO_RUNS", r"C:\cosmo-runs")
AHFD = os.environ.get("COSMO_AHF", r"D:\cargo-target\tmp\ahf")
VARS = ("ahf_r", "ahf_cin_m", "ahf_cin_rvir", "ahf_cin_inhost_x15")


def rhalo_rows(A, halos_path):
    H = X.read_ahf_halos(halos_path)
    hid = H["ID"].astype(np.int64)
    assert np.array_equal(hid, A.hid), "halo order differs from the reduced npz"
    return H["Rhalo"] / 1000.0          # kpc/h -> Mpc/h


def variants(A, M, qa, groups, thresholds, rvir):
    ng = len(M.h_nfof)
    out = {f"{v}_{t:g}": np.full(ng, np.nan) for v in VARS for t in thresholds}
    rr = []
    for g in np.unique(groups):
        i = int(qa["row"][g])
        if i < 0:
            continue
        host = A.members(i)
        r200m = (A.mhalo[i] / (4.0 / 3.0 * math.pi * 200.0 * AC_.RHO_C)) ** (1.0 / 3.0)
        rr.append(rvir[i] / r200m)
        kids = A.kids.get(i, [])
        mem = [A.members(k) for k in kids]
        inh = np.array([np.isin(m_, host).sum() for m_ in mem], float)
        npk = np.array([A.npart[k] for k in kids], float)
        if kids:
            dv = (A.pos[kids] - A.pos[i] + M.box / 2) % M.box - M.box / 2
            d = np.sqrt((dv ** 2).sum(1))
            cin_m, cin_r = d < r200m, d < rvir[i]
        else:
            cin_m = cin_r = np.zeros(0, bool)
        for t in thresholds:
            sels = {"ahf_r": npk >= t, "ahf_cin_m": cin_m & (npk >= t), "ahf_cin_rvir": cin_r & (npk >= t),
                    "ahf_cin_inhost_x15": cin_m & (inh >= 1.5 * t)}
            for v, sel in sels.items():
                if sel.any():
                    sid = np.unique(np.concatenate([mem[j] for j in np.where(sel)[0]]))
                    out[f"{v}_{t:g}"][g] = float(len(host) - np.isin(host, sid).sum())
                else:
                    out[f"{v}_{t:g}"][g] = float(len(host))
    return out, rr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ahf", default=os.path.join(AHFD, "npz"))
    ap.add_argument("--halos", default=os.path.join(AHFD, "work"))
    ap.add_argument("--root3d", default=os.path.join(RUNS, "exp-3d"))
    ap.add_argument("--out", default=os.path.join(RUNS, "analysis_v52", "round5"))
    a = ap.parse_args()
    cfg = d3.Cfg()
    groups, rratio = {}, {}
    for seed, runs in sorted(X.runs_3d(a.root3d).items()):
        cname, cf, _ = [r for r in runs if r[2] == 0][0]
        C = io3.load(cf, cname)
        A_c = X.AHF(os.path.join(a.ahf, cname + ".npz"))
        rv_c = rhalo_rows(A_c, os.path.join(a.halos, cname + ".z0.000.AHF_halos"))
        for wname, wf, mhm in sorted((r for r in runs if r[2] > 0), key=lambda r: r[2]):
            W = io3.load(wf, wname)
            A_w = X.AHF(os.path.join(a.ahf, wname + ".npz"))
            rv_w = rhalo_rows(A_w, os.path.join(a.halos, wname + ".z0.000.AHF_halos"))
            thr = {k: v for k, v in AC_.depth_thresholds(mhm).items() if k != "nthr_50"}
            tl = sorted(set(thr.values()))
            qc = X.group_quantities(A_c, C, tl)
            qw = X.group_quantities(A_w, W, tl)
            P = d3.prepare(C, W, cfg)
            iw, ic = P["iw"], P["ic"]
            k = d3.window_mask(W.h_nfof[iw], C.h_nfof[ic], mhm, cfg)
            aw, bc = iw[k], ic[k]
            ok = (qw["row"][aw] >= 0) & (qc["row"][bc] >= 0)
            aw, bc = aw[ok], bc[ok]
            vc, rrc = variants(A_c, C, qc, bc, tl, rv_c)
            vw, rrw = variants(A_w, W, qw, aw, tl, rv_w)
            rratio.setdefault(f"{mhm:g}", []).extend(rrc + rrw)
            u = P["patch_c"][bc]
            g = groups.setdefault(f"{mhm:g}", {})
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = np.log(qw["excl_20"][aw] / qc["excl_20"][bc]) - np.log(qw["incl"][aw] / qc["incl"][bc])
                g.setdefault("ahf|native", []).append((lr, u, (qw["incl"][aw] > qw["excl_20"][aw]) | (qc["incl"][bc] > qc["excl_20"][bc])))
                for name, t in thr.items():
                    for v in VARS:
                        ew_, ec_ = vw[f"{v}_{t:g}"], vc[f"{v}_{t:g}"]
                        lr = np.log(ew_[aw] / ec_[bc]) - np.log(qw["incl"][aw] / qc["incl"][bc])
                        g.setdefault(f"{v}|{name}", []).append((lr, u, (qw["incl"][aw] > ew_[aw]) | (qc["incl"][bc] > ec_[bc])))
            print(f"seed {seed} M_hm {mhm:g}: n={len(aw)}", flush=True)
    res = dict(meta=dict(note="FoF-window central pairs with an AHF host in both members (as Table 8); hierarchical seed-and-block bootstrap "
                              "(estimators.combined_median); r200c(Mhalo) uses RHO_C of aperture_check.py; Rhalo from *.AHF_halos"),
               rhalo_over_r200_mhalo={m: dict(median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)), n=len(v)) for m, v in rratio.items()},
               pooled={})
    for m, gm in groups.items():
        res["pooled"][m] = {}
        for k_, v in gm.items():
            r = es.combined_median(v, None, cfg.n_boot)
            res["pooled"][m][k_] = {x: r.get(x) for x in ("n", "ratio", "lo", "hi", "gmean", "gmean_lo", "gmean_hi", "p_sub", "status")}
            if k_.endswith("|native") or "R15" in k_ or "R5" in k_:
                print(m, k_, "median %.4f mean %.4f [%.4f, %.4f] p_sub %.3f" % (r["ratio"], r["gmean"], r["gmean_lo"], r["gmean_hi"], r["p_sub"]))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "ahf_cin_rvir.json"), "w"), indent=1, default=float)
    print("rhalo/r200(Mhalo):", res["rhalo_over_r200_mhalo"])
    print("written", os.path.join(a.out, "ahf_cin_rvir.json"))


if __name__ == "__main__":
    main()

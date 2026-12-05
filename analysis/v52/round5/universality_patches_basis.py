#!/usr/bin/env python
r"""Round 5 (referee R4, item M1.3): patch-size and contrast-basis sensitivity of the Section 7.1
2D universality ("collapse") test.  New file; imports, does not modify, analysis/v52/suppression_clean.py.
Read-only on every run directory, cache and earlier output.

    python -I universality_patches_basis.py [--out C:\cosmo-runs\analysis_v52\round5] [--n-rot 20]

Data: 2D seed 1 (6144^2, exp-v4), the same per-patch counts as suppression_clean.py --part 2d.
The 5 x 5 patch counts are the 10 x 10 unit histograms summed over nested 2 x 2 blocks
(patch index ix*10+iy -> (ix//2)*5 + iy//2), i.e. the same box partition at half the resolution.

Statistic (paper headline = suppression_clean.py block f, "shrunk" + "boot"):
  z = Q'y, Q an orthonormal basis of the within-bin contrasts; delete-one-patch jackknife covariance
  of z, shrunk; T = z' S^-1 z; p from a bootstrap of the whole procedure (patch multiplicities from
  rng_for(seed, 'patch|v5'), covariance re-estimated in every replicate, null imposed by centring).

Variants (each at 10 x 10 and 5 x 5 patches):
  helmert_diag     original: Helmert basis, correlations shrunk to identity (Schaefer-Strimmer target D)
  revhelmert_diag  Helmert with the model order reversed within each bin (other reference model), target D
  blockrot_diag    K random orthogonal rotations within each bin's contrast block, target D
  fullrot_diag     K Haar-random rotations of the whole contrast space, target D
  lw_identity      [invariant] Ledoit-Wolf 2004: S* = (1-d) S + d (tr S / p) I in contrast space
  proj_bindiag     [invariant] contrast-space jackknife S shrunk towards Q' diag(S_y) Q (projected
                   bin-basis variances); Schaefer-Strimmer-type intensity over all entries (Frobenius,
                   rotation-invariant)
  bin_shrunk_proj  [invariant] target-D shrinkage in the ORIGINAL bin basis, then projected:
                   T = z' (Q' S_y* Q)^-1 z  (= GLS collapse chi2 of suppression_clean.py blocks c/d)
Invariance of the three invariant variants is checked numerically (T in a rotated basis).
"""
import argparse, csv, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
V52 = os.path.normpath(os.path.join(HERE, ".."))
AN = os.path.normpath(os.path.join(V52, ".."))
for p in (V52, os.path.join(AN, "v51"), os.path.join(AN, "v3d"), os.path.join(AN, "v4")):
    sys.path.insert(0, p)
import numpy as np  # noqa: E402
import suppression_clean as SC  # noqa: E402  (functions only; main() is not run)

RUNS = SC.RUNS


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- data
def build_counts(exp, work):
    """Per-patch (10 x 10) counts exactly as suppression_clean.part2d. Returns dict + xc + cfg."""
    import run_v51 as RV
    from v51lib import d2, load2d
    from v4lib import core as c4
    cfg = d2.Cfg()
    cache = os.path.join(work, "cache")
    cdm, wdm = RV.models_2d(exp)
    C = load2d.load_model(cdm, cache)
    v4c = cfg.v4()
    edges = c4.xgrid(v4c)
    NP = cfg.npatch ** 2
    pcC = d2.patch_of(C, cfg.npatch)
    counts = {}
    for mhm, wd in wdm.items():
        W = load2d.load_model(wd, cache)
        pwW = d2.patch_of(W, cfg.npatch)
        valid = edges[:-1] * mhm >= cfg.m_complete * (1 - 1e-9)
        for d, (mc, mw) in dict(fof=(C.h_nfof, W.h_nfof), excl=(C.h_mcen, W.h_mcen), incl=(C.h_incl, W.h_incl)).items():
            counts.setdefault(("field", d), {})[mhm] = (c4.unit_hist(mc / mhm, pcC, NP, edges), c4.unit_hist(mw / mhm, pwW, NP, edges), valid)
        hc, hw, _ = c4.pair_hosts(C, W, v4c)
        sat_c, hrow_c = c4.counted_sats(C)
        sat_w, hrow_w = c4.counted_sats(W)
        n_pairs = len(hc)
        unit_of_c = np.full(len(C.h_id), -1, np.int64); unit_of_c[hc] = np.arange(n_pairs)
        unit_of_w = np.full(len(W.h_id), -1, np.int64); unit_of_w[hw] = np.arange(n_pairs)
        ic = np.where(sat_c & (unit_of_c[np.where(hrow_c >= 0, hrow_c, 0)] >= 0))[0]
        iw = np.where(sat_w & (unit_of_w[np.where(hrow_w >= 0, hrow_w, 0)] >= 0))[0]
        patch_unit = pcC[hc]
        pc_, pw_ = patch_unit[unit_of_c[hrow_c[ic]]], patch_unit[unit_of_w[hrow_w[iw]]]
        for d, (mc, mw) in dict(excl=(C.b_mpeak, W.b_mpeak), incl=(C.b_mpeak_incl, W.b_mpeak_incl)).items():
            counts.setdefault(("sub_all", d), {})[mhm] = (c4.unit_hist(mc[ic] / mhm, pc_, NP, edges), c4.unit_hist(mw[iw] / mhm, pw_, NP, edges), valid)
        log("  loaded", mhm)
        del W
    return counts, edges, cfg


def coarsen(H, P_from=10, f=2):
    """Sum a (P_from^2, nb) unit histogram over nested f x f blocks."""
    P2 = P_from // f
    ix, iy = np.divmod(np.arange(P_from * P_from), P_from)
    lab = (ix // f) * P2 + iy // f
    out = np.zeros((P2 * P2, H.shape[1]))
    np.add.at(out, lab, H)
    return out


# ----------------------------------------------------------------------------- shrinkage targets
def _samples(zd):
    n = zd.shape[0]
    return (zd - zd.mean(0)) * math.sqrt(n - 1), n


def shrink_lw_identity(zd):
    """Ledoit & Wolf (2004) shrinkage towards (tr S / p) I on the scaled jackknife samples. Rotation-invariant."""
    Z, n = _samples(zd)
    S = Z.T @ Z / n
    p = S.shape[0]
    mu = np.trace(S) / p
    d2 = float(((S - mu * np.eye(p)) ** 2).sum())
    nz = (Z ** 2).sum(1)                                     # z_k' z_k
    zSz = np.einsum("ki,ij,kj->k", Z, S, Z)
    b2bar = float((nz ** 2 - 2 * zSz + (S ** 2).sum()).sum() / n ** 2)
    b2 = min(b2bar, d2)
    dl = b2 / d2 if d2 > 0 else 1.0
    return dl * mu * np.eye(p) + (1 - dl) * S, dl


def shrink_to_target(zd, Tg):
    """S shrunk towards a given target Tg with a Schaefer-Strimmer-type intensity summed over ALL entries
    (Frobenius norms, hence rotation-invariant when Tg transforms covariantly)."""
    Z, n = _samples(zd)
    S = Z.T @ Z / n
    # sum_ij Var(s_ij) ~ n/(n-1)^3 sum_k ||w_k - wbar||_F^2, w_k = z_k z_k'
    nz = (Z ** 2).sum(1)
    zSz = np.einsum("ki,ij,kj->k", Z, S, Z)
    sv = n / (n - 1) ** 3 * float((nz ** 2 - 2 * zSz + (S ** 2).sum()).sum())
    den = float(((S - Tg) ** 2).sum())
    lam = float(np.clip(sv / max(den, 1e-300), 0.0, 1.0))
    return lam * Tg + (1 - lam) * S, lam


def helmert(ent, bins, reverse=False):
    N = len(ent)
    Q, blocks = [], []
    for j in bins:
        idx = [r_ for r_, (m, jj) in enumerate(ent) if jj == j]
        if reverse:
            idx = idx[::-1]
        start = len(Q)
        for i in range(1, len(idx)):
            q = np.zeros(N)
            q[idx[:i]] = 1.0
            q[idx[i]] = -float(i)
            Q.append(q / math.sqrt(i * (i + 1)))
        blocks.append((start, len(Q)))
    return np.array(Q).T, blocks


def haar(rng, k):
    A = rng.standard_normal((k, k))
    q, r = np.linalg.qr(A)
    return q * np.sign(np.diag(r))


# ----------------------------------------------------------------------------- one test
def run_test(CU, WU, ent, bins, tc, wts, seed, key, n_rot, st4):
    """All variants for one (sample, definition, x-range) at one patch resolution."""
    N = len(ent)
    y = SC.ratio_from(CU, WU)
    Yb = SC.ratio_from(CU, WU, wts)
    okb = np.all(np.isfinite(Yb), 1)
    Yb, wv = Yb[okb], wts[okb]
    QH, blocks = helmert(ent, bins)
    QR, _ = helmert(ent, bins, reverse=True)
    dof = QH.shape[1]
    bases = {"helmert_diag": [QH], "revhelmert_diag": [QR], "blockrot_diag": [], "fullrot_diag": []}
    for k in range(n_rot):
        rng = st4.rng_for(seed, f"rot|block|{key}|{k}")
        R = np.zeros((dof, dof))
        for a, b in blocks:
            R[a:b, a:b] = haar(rng, b - a)
        bases["blockrot_diag"].append(QH @ R)
        bases["fullrot_diag"].append(QH @ haar(st4.rng_for(seed, f"rot|full|{key}|{k}"), dof))
    Qchk = QH @ haar(st4.rng_for(seed, f"rot|check|{key}"), dof)          # invariance check basis

    def stat(zv, S, uv):
        Pz = np.linalg.inv(S)
        T = float(zv @ Pz @ zv)
        a_ = float(uv @ Pz @ uv)
        return T, float(uv @ Pz @ zv) / a_, 1.0 / math.sqrt(a_)

    def cov_variant(name, ydx, Q):
        """(S, lambda) for the covariance of z = Q'y under a variant, from pseudo-values ydx (n, N)."""
        zd = ydx @ Q
        if name.endswith("_diag"):
            return SC.shrink_corr(zd)
        if name == "lw_identity":
            return shrink_lw_identity(zd)
        if name == "proj_bindiag":
            Zy, n = _samples(ydx)
            Dy = np.diag((Zy ** 2).sum(0) / n)
            return shrink_to_target(zd, Q.T @ Dy @ Q)
        if name == "bin_shrunk_proj":
            Cs, lam = SC.shrink_corr(ydx)
            return Q.T @ Cs @ Q, lam
        raise KeyError(name)

    yd = SC.jackknife_pseudo(CU, WU)
    plan = [(nm, i, Q) for nm, Ql in bases.items() for i, Q in enumerate(Ql)]
    plan += [(nm, 0, QH) for nm in ("lw_identity", "proj_bindiag", "bin_shrunk_proj")]
    obs = {}
    for nm, i, Q in plan:
        S, lam = cov_variant(nm, yd, Q)
        T, bt, be = stat(Q.T @ y, S, Q.T @ tc)
        obs[(nm, i)] = dict(T=T, lam=lam, beta=bt, beta_err_gls=be)
    inv_check = {}
    for nm in ("lw_identity", "proj_bindiag", "bin_shrunk_proj"):
        S, _ = cov_variant(nm, yd, Qchk)
        T2, _, _ = stat(Qchk.T @ y, S, Qchk.T @ tc)
        inv_check[nm] = dict(T_helmert=obs[(nm, 0)]["T"], T_rotated=T2, rel_diff=abs(T2 - obs[(nm, 0)]["T"]) / obs[(nm, 0)]["T"])
    S, _ = SC.shrink_corr(yd @ Qchk)
    T2, _, _ = stat(Qchk.T @ y, S, Qchk.T @ tc)
    inv_check["helmert_diag(non-invariant)"] = dict(T_helmert=obs[("helmert_diag", 0)]["T"], T_rotated=T2)
    null = {k: [] for k in obs}
    bnull = {k: [] for k in obs}
    nskip = 0
    for b in range(len(Yb)):
        ydb = SC.jackknife_pseudo(CU, WU, wv[b])
        if not np.all(np.isfinite(ydb)):
            nskip += 1
            continue
        for nm, i, Q in plan:
            S, _ = cov_variant(nm, ydb, Q)
            zb, z = Q.T @ Yb[b], Q.T @ y
            Tb, _, _ = stat(zb - z, S, Q.T @ tc)
            null[(nm, i)].append(Tb)
            if i == 0:
                _, bb, _ = stat(zb, S, Q.T @ tc)
                bnull[(nm, i)].append(bb)
    from v51lib import estimators as es
    out = dict(n_entries=N, n_bins=len(bins), dof=dof, n_boot_finite=int(okb.sum()), n_rep=int(len(Yb) - nskip),
               invariance_check=inv_check, variants={})
    for nm in bases.keys() | {"lw_identity", "proj_bindiag", "bin_shrunk_proj"}:
        reps = []
        for (n2, i), o in obs.items():
            if n2 != nm:
                continue
            Tn = np.array(null[(n2, i)])
            r = dict(o, p_chi2=es.chi2_sf(o["T"], dof), p_boot=float((1 + (Tn >= o["T"]).sum()) / (len(Tn) + 1)),
                     null_T_mean=float(Tn.mean()), null_T_q95=float(np.percentile(Tn, 95)), null_T_q99=float(np.percentile(Tn, 99)),
                     null_T_max=float(Tn.max()), T_over_null_q99=o["T"] / float(np.percentile(Tn, 99)))
            if bnull[(n2, i)]:
                Bn = np.array(bnull[(n2, i)])
                r["beta_boot_sd"] = float(np.std(Bn, ddof=1))
            reps.append(r)
        if len(reps) == 1:
            out["variants"][nm] = reps[0]
        else:
            ps = np.array([r["p_boot"] for r in reps]); Ts = np.array([r["T"] for r in reps])
            out["variants"][nm] = dict(n_bases=len(reps), p_boot_min=float(ps.min()), p_boot_median=float(np.median(ps)), p_boot_max=float(ps.max()),
                                       T_min=float(Ts.min()), T_median=float(np.median(Ts)), T_max=float(Ts.max()),
                                       null_T_mean_median=float(np.median([r["null_T_mean"] for r in reps])),
                                       T_over_null_q99_min=float(min(r["T_over_null_q99"] for r in reps)),
                                       lam_median=float(np.median([r["lam"] for r in reps])), per_basis=reps)
    return out


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52\round5")
    ap.add_argument("--exp", default=r"D:\cosmo-runs\experiments\exp-v4")
    ap.add_argument("--work", default=r"D:\cosmo-runs\analysis_v5_work")
    ap.add_argument("--n-rot", type=int, default=20)
    ap.add_argument("--only", default="", help="comma list sample|def|tag to restrict (debug)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from v4lib import stats as st4
    from v51lib import estimators as es
    t0 = time.time()
    counts, edges, cfg = build_counts(a.exp, a.work)
    xc = np.sqrt(edges[:-1] * edges[1:])
    with open(os.path.join(RUNS, "analysis_v52", "suppression", "univ2d.json"), encoding="utf-8") as f:
        ref = json.load(f)
    NP10 = cfg.npatch ** 2
    wts10 = st4.boot_weights(st4.rng_for(cfg.seed, "patch|v5"), NP10, cfg.n_boot_curve)
    wts5 = st4.boot_weights(st4.rng_for(cfg.seed, "patch|v5"), 25, cfg.n_boot_curve)   # same key, 25 units
    only = set(s for s in a.only.split(",") if s)
    J = {"meta": dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), script="analysis/v52/round5/universality_patches_basis.py",
                      suite="2D seed 1, 6144^2 (exp-v4)", n_boot=int(cfg.n_boot_curve), seed=cfg.seed,
                      streams="bootstrap multiplicities: rng_for(seed,'patch|v5') with 100 units (10x10) and with 25 units (5x5); "
                              "rotations: rng_for(seed,'rot|block|<sample>|<def>|<range>|<patches>|k'), 'rot|full|...', 'rot|check|...'",
                      patches_5x5="10x10 unit histograms summed over nested 2x2 blocks", n_rot=a.n_rot,
                      reference="C:/cosmo-runs/analysis_v52/suppression/univ2d.json (read only)"), "tests": {}}
    rows = []
    for (samp, d), byM in counts.items():
        keys = sorted(byM)
        t = np.log10(np.array(keys, float))
        for tag, xmax, xmin in (("x_le_10", 10.0, 0.0), ("x_le_30", 30.0, 0.0), ("x_0p5_to_10", 10.0, 0.5)):
            if only and f"{samp}|{d}|{tag}" not in only:
                continue
            ent = []
            for m, k in enumerate(keys):
                cu, wu, valid = byM[k]
                y = SC.ratio_from(cu, wu)
                use = valid & (cu.sum(0) >= cfg.min_ncdm_univ) & (xc <= xmax * 1.0001) & (xc >= xmin * 0.9999) & np.isfinite(y)
                ent += [(m, j) for j in np.where(use)[0]]
            cnt = {}
            for m, j in ent:
                cnt[j] = cnt.get(j, 0) + 1
            ent = [(m, j) for m, j in ent if cnt[j] >= 2]
            bins = sorted({j for _, j in ent})
            CU = np.stack([byM[keys[m]][0][:, j] for m, j in ent], 1)
            WU = np.stack([byM[keys[m]][1][:, j] for m, j in ent], 1)
            tc = np.array([t[m] for m, _ in ent]) - t.mean()
            res = {}
            for pl, cu_, wu_, w_ in (("10x10", CU, WU, wts10), ("5x5", coarsen(CU), coarsen(WU), wts5)):
                key = f"{samp}|{d}|{tag}|{pl}"
                res[pl] = run_test(cu_, wu_, ent, bins, tc, w_, cfg.seed, key, a.n_rot, st4)
                log(key, "done", f"{time.time() - t0:.0f}s")
            # reproduction against univ2d.json (10x10, original Helmert + target D; and bin-basis (c)/(d))
            R0 = ref[samp][d][tag]
            v = res["10x10"]["variants"]
            rep = dict(
                f_shrunk_T=(v["helmert_diag"]["T"], R0["f_contrast"]["shrunk"]["collapse_chi2"]),
                f_lambda=(v["helmert_diag"]["lam"], R0["f_contrast"]["shrunk"]["lambda_shrink"]),
                f_p_chi2=(v["helmert_diag"]["p_chi2"], R0["f_contrast"]["shrunk"]["p_chi2"]),
                f_p_boot=(v["helmert_diag"]["p_boot"], R0["f_contrast"]["boot"]["p_boot"]),
                f_null_T_mean=(v["helmert_diag"]["null_T_mean"], R0["f_contrast"]["boot"]["null_T_mean"]),
                f_beta=(v["helmert_diag"]["beta"], R0["f_contrast"]["shrunk"]["beta"]),
                f_beta_boot_sd=(v["helmert_diag"]["beta_boot_sd"], R0["f_contrast"]["boot"]["beta_boot_sd"]),
                c_T=(v["bin_shrunk_proj"]["T"], R0["c_jk_shrunk"]["collapse_chi2"]),
                c_lambda=(v["bin_shrunk_proj"]["lam"], R0["c_jk_shrunk"]["lambda_shrink"]),
                d_p_boot=(v["bin_shrunk_proj"]["p_boot"], R0["d_boot_calibrated"]["p_boot"]),
                d_null_T_mean=(v["bin_shrunk_proj"]["null_T_mean"], R0["d_boot_calibrated"]["null_T_mean"]),
                dof=(res["10x10"]["dof"], R0["f_contrast"]["dof"]))
            res["reproduction"] = {k: dict(mine=x, original=o, exact=(x == o), rel_diff=(abs(x - o) / abs(o) if o else abs(x - o)))
                                   for k, (x, o) in rep.items()}
            J["tests"][f"{samp}|{d}|{tag}"] = res
            maxrel = max(r["rel_diff"] for r in res["reproduction"].values())
            log(f"  reproduction max rel diff {maxrel:.2e}; exact: {all(r['exact'] for r in res['reproduction'].values())}")
            for pl in ("10x10", "5x5"):
                vv = res[pl]["variants"]
                row = [samp, d, tag, pl, res[pl]["dof"], res[pl]["n_rep"]]
                for nm in ("helmert_diag", "revhelmert_diag", "lw_identity", "proj_bindiag", "bin_shrunk_proj"):
                    row += [vv[nm]["T"], vv[nm]["lam"], vv[nm]["p_boot"], vv[nm]["null_T_mean"]]
                for nm in ("blockrot_diag", "fullrot_diag"):
                    row += [vv[nm]["T_median"], vv[nm]["p_boot_min"], vv[nm]["p_boot_median"], vv[nm]["p_boot_max"]]
                rows.append(row)
    hdr = ["sample", "definition", "x_range", "patches", "dof", "n_rep"]
    for nm in ("helmert_diag", "revhelmert_diag", "lw_identity", "proj_bindiag", "bin_shrunk_proj"):
        hdr += [f"{nm}_T", f"{nm}_lambda", f"{nm}_p_boot", f"{nm}_null_T_mean"]
    for nm in ("blockrot_diag", "fullrot_diag"):
        hdr += [f"{nm}_T_median", f"{nm}_p_min", f"{nm}_p_median", f"{nm}_p_max"]
    tag_ = "_debug" if only else ""
    SC.wcsv(os.path.join(a.out, f"universality_patches_basis{tag_}.csv"), hdr, rows)
    J["meta"]["runtime_s"] = time.time() - t0
    with open(os.path.join(a.out, f"universality_patches_basis{tag_}.json"), "w", encoding="utf-8") as f:
        json.dump(SC.jsonable(J), f, indent=1)
    log("written", a.out)


if __name__ == "__main__":
    main()

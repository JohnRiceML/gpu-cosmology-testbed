#!/usr/bin/env python
r"""Round 5, referee R4 M3.1 (review v5.2c): the n_min = 60 mean-of-ln r sign flip of Section 5.2.

Paper: on the ten 3072^2 seeds (2-11), with the finder re-run at a = 1,
  residual median  native60(750) - native20(250) = +0.023 +- 0.005, add-back +0.013 +- 0.005;
  mean of ln r     native60(750) - native20(250) = +0.020 +- 0.009, add-back -0.017 +- 0.009.
(e6_nmin60_summary.csv, analysis/v51/extras_v51.py block_nmin60.)

Samples per seed (FoF-window central pairs, exactly d2.prepare + d2.window_mask as block_nmin60):
  A  = 250 model, finder n_min = 20 (native depth 12.5): native excl/FoF double ratio  (reference)
  N  = 750 model, finder n_min = 60 (native depth 12.5): native
  B  = 750 model, finder n_min = 20, satellites < 60 particles added back (depth_R12.5)
  N20= 750 model, finder n_min = 20, native (depth 37.5; context only)
Outputs (C:\cosmo-runs\analysis_v52\round5):
  m31_nmin60_tails.json  per-seed and pooled distributions, robust location statistics, ten-seed
                         paired tests of N-A, B-A, N-B for every statistic, pair-level N vs B
                         decomposition (common pairs / composition / WDM vs CDM side), top pairs.
  m31_nmin60_tails.png   pooled ECDF tails and per-seed robust means.
Read-only; no RNG is used (all statistics are deterministic).

    python -I m31_nmin60_tails.py
"""
import math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r5common as R  # noqa: E402
import numpy as np  # noqa: E402
from v51lib import d2, estimators as es  # noqa: E402

ROOT = os.path.join(R.WORK, "rerun2d_seeds")
STATS = ("mean", "median", "trim05", "trim10", "trim25", "wins05", "wins10")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pairs(C, W, cfg):
    P = d2.prepare(C, W, cfg)
    k = d2.window_mask(W.h_nfof[P["iw"]], C.h_nfof[P["ic"]], W.mhm, cfg)
    return P, P["iw"][k], P["ic"][k]


def main():
    os.makedirs(R.OUT, exist_ok=True)
    cfg = d2.Cfg()
    seeds = list(range(2, 12))
    J = dict(meta=dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), script="analysis/v52/round5/m31_nmin60_tails.py", root=ROOT,
                       samples=dict(A="250 model, n_min=20, native", N="750 model, n_min=60, native", B="750 model, n_min=20, add-back < 60 particles",
                                    N20="750 model, n_min=20, native")), seeds={})
    pooled = {k: [] for k in ("A", "N", "B", "N20")}
    common_rows = []      # pooled pair-level N vs B on common pairs
    for s in seeds:
        r20, r60 = os.path.join(ROOT, "nmin_20", f"seed{s}"), os.path.join(ROOT, "nmin_60", f"seed{s}")
        C20 = R.load2d_model(os.path.join(r20, "cdm"))
        C60 = R.load2d_model(os.path.join(r60, "cdm"))
        W54 = R.load2d_model(os.path.join(r20, "wdm_khm0.54"))
        W31 = R.load2d_model(os.path.join(r20, "wdm_khm0.31"))
        W31n = R.load2d_model(os.path.join(r60, "wdm_khm0.31"))
        # the n_min = 60 group catalogue is the n_min = 20 one truncated at 60 particles (same FoF, same mass order):
        # row i of the n60 catalogue is row i of the n20 catalogue (checked on the FoF masses)
        same_fof_c = bool(len(C60.h_nfof) <= len(C20.h_nfof) and np.array_equal(C20.h_nfof[:len(C60.h_nfof)], C60.h_nfof))
        same_fof_w = bool(len(W31n.h_nfof) <= len(W31.h_nfof) and np.array_equal(W31.h_nfof[:len(W31n.h_nfof)], W31n.h_nfof))
        # A
        PA, aA, bA = pairs(C20, W54, cfg)
        lrA = np.log(W54.h_mcen[aA] / C20.h_mcen[bA]) - np.log(W54.h_nfof[aA] / C20.h_nfof[bA])
        # N20 and B (same pairs)
        PB, aB, bB = pairs(C20, W31, cfg)
        thr = W31.mhm / 12.5
        ec = es.excl_with_threshold(C20.h_mcen, PB["sat_c"][0], PB["sat_c"][1], np.full(len(C20.h_mcen), thr))
        ew = es.excl_with_threshold(W31.h_mcen, PB["sat_w"][0], PB["sat_w"][1], np.full(len(W31.h_mcen), thr))
        lrB = np.log(ew[aB] / ec[bB]) - np.log(W31.h_nfof[aB] / C20.h_nfof[bB])
        lrN20 = np.log(W31.h_mcen[aB] / C20.h_mcen[bB]) - np.log(W31.h_nfof[aB] / C20.h_nfof[bB])
        # N
        PN, aN, bN = pairs(C60, W31n, cfg)
        lrN = np.log(W31n.h_mcen[aN] / C60.h_mcen[bN]) - np.log(W31n.h_nfof[aN] / C60.h_nfof[bN])
        S = dict(n=dict(A=len(lrA), N=len(lrN), B=len(lrB)), same_fof_cdm=same_fof_c, same_fof_wdm=same_fof_w, thr_addback=thr,
                 dist={k: R.describe(v) for k, v in (("A", lrA), ("N", lrN), ("B", lrB), ("N20", lrN20))})
        for k, v in (("A", lrA), ("N", lrN), ("B", lrB), ("N20", lrN20)):
            pooled[k].append(v)
        # pair-level N vs B: key on (WDM group row, CDM group row); valid because the n60 rows are a prefix of the n20 rows
        dec = dict()
        if same_fof_c and same_fof_w:
            kN = aN.astype(np.int64) * 10 ** 8 + bN
            kB = aB.astype(np.int64) * 10 ** 8 + bB
            com, iN, iB = np.intersect1d(kN, kB, return_indices=True)
            onlyN = np.setdiff1d(np.arange(len(kN)), iN)
            onlyB = np.setdiff1d(np.arange(len(kB)), iB)
            d = lrN[iN] - lrB[iB]
            # WDM-side and CDM-side parts of the common-pair difference: ln(excl_N / excl_B) of each member
            dW = np.log(W31n.h_mcen[aN[iN]] / ew[aB[iB]])
            dC = np.log(C60.h_mcen[bN[iN]] / ec[bB[iB]])
            mNc, mBc = float(lrN[iN].mean()), float(lrB[iB].mean())
            dec = dict(n_common=int(len(com)), n_only_N=int(len(onlyN)), n_only_B=int(len(onlyB)),
                       mean_N=float(lrN.mean()), mean_B=float(lrB.mean()), mean_N_common=mNc, mean_B_common=mBc,
                       mean_N_onlyN=float(lrN[onlyN].mean()) if len(onlyN) else None, mean_B_onlyB=float(lrB[onlyB].mean()) if len(onlyB) else None,
                       diff_total=float(lrN.mean() - lrB.mean()), diff_common=mNc - mBc,
                       diff_composition=float((lrN.mean() - mNc) - (lrB.mean() - mBc)),
                       common_mean_dWDM=float(dW.mean()), common_mean_dCDM=float(-dC.mean()),
                       common_median_d=float(np.median(d)), common_frac_d_zero=float((np.abs(d) < 1e-12).mean()),
                       common_frac_d_pos=float((d > 1e-12).mean()), common_frac_d_neg=float((d < -1e-12).mean()),
                       common_d=R.describe(d),
                       median_N_common=float(np.median(lrN[iN])), median_B_common=float(np.median(lrB[iB])))
            # how much of the sub-60 satellite mass each scheme gives back to the central, relative to the n_min = 20 central:
            # add-back: ln(excl_addback / excl_n20); native: ln(excl_n60 / excl_n20) (same group rows)
            for side, M20, Mn, e_add, rows_n, rows_b in (("cdm", C20, C60, ec, bN[iN], bB[iB]), ("wdm", W31, W31n, ew, aN[iN], aB[iB])):
                g_add = np.log(e_add[rows_b] / M20.h_mcen[rows_b])
                g_nat = np.log(Mn.h_mcen[rows_n] / M20.h_mcen[rows_b])
                dec[f"{side}_gain_addback"] = dict(mean=float(g_add.mean()), median=float(np.median(g_add)))
                dec[f"{side}_gain_native60"] = dict(mean=float(g_nat.mean()), median=float(np.median(g_nat)),
                                                    frac_lt_addback=float((g_nat < g_add - 1e-12).mean()), frac_gt_addback=float((g_nat > g_add + 1e-12).mean()))
            ordr = np.argsort(-np.abs(d))
            cs = np.cumsum(d[ordr])
            dec["share_of_common_sum_top5"] = float(cs[min(4, len(cs) - 1)] / d.sum()) if d.sum() != 0 else None
            dec["share_of_common_sum_top10"] = float(cs[min(9, len(cs) - 1)] / d.sum()) if d.sum() != 0 else None
            for j in range(len(d)):
                common_rows.append((s, float(d[j]), float(dW[j]), float(-dC[j]), float(lrN[iN][j]), float(lrB[iB][j]),
                                    float(W31.h_nfof[aB[iB][j]]), float(C20.h_nfof[bB[iB][j]]),
                                    float(W31n.h_mcen[aN[iN][j]] / W31.h_nfof[aB[iB][j]]), float(ew[aB[iB][j]] / W31.h_nfof[aB[iB][j]]),
                                    float(C60.h_mcen[bN[iN][j]] / C20.h_nfof[bB[iB][j]]), float(ec[bB[iB][j]] / C20.h_nfof[bB[iB][j]])))
            dec["only_N"] = R.describe(lrN[onlyN]) if len(onlyN) > 1 else None
            dec["only_B"] = R.describe(lrB[onlyB]) if len(onlyB) > 1 else None
        S["N_vs_B"] = dec
        J["seeds"][s] = S
        log("seed", s, "nA", len(lrA), "nN", len(lrN), "nB", len(lrB), "meanN-A %.4f meanB-A %.4f" % (lrN.mean() - lrA.mean(), lrB.mean() - lrA.mean()),
            "common", dec.get("n_common"), "onlyN", dec.get("n_only_N"), "onlyB", dec.get("n_only_B"))
    # ten-seed paired tests of every location statistic
    tests = {}
    for st in STATS:
        for lab, x, y in (("N_minus_A", "N", "A"), ("B_minus_A", "B", "A"), ("N_minus_B", "N", "B"), ("N20_minus_A", "N20", "A")):
            v = [J["seeds"][s]["dist"][x][st] - J["seeds"][s]["dist"][y][st] for s in seeds]
            tests.setdefault(st, {})[lab] = dict(R.paired_t(v), per_seed=v)
    J["ten_seed_paired"] = tests
    # pooled distributions
    J["pooled"] = {k: R.describe(np.concatenate(v)) for k, v in pooled.items()}
    # decomposition summary across seeds
    dk = ("diff_total", "diff_common", "diff_composition", "common_mean_dWDM", "common_mean_dCDM")
    J["N_vs_B_summary"] = {k: dict(R.paired_t([J["seeds"][s]["N_vs_B"][k] for s in seeds]), per_seed=[J["seeds"][s]["N_vs_B"][k] for s in seeds]) for k in dk}
    for side in ("cdm", "wdm"):
        for g in ("addback", "native60"):
            for st in ("mean", "median"):
                k = f"{side}_gain_{g}"
                J["N_vs_B_summary"][f"{k}_{st}"] = R.paired_t([J["seeds"][s]["N_vs_B"][k][st] for s in seeds])
        k = f"{side}_gain_native60"
        J["N_vs_B_summary"][f"{side}_frac_native_lt_addback"] = R.paired_t([J["seeds"][s]["N_vs_B"][k]["frac_lt_addback"] for s in seeds])
        J["N_vs_B_summary"][f"{side}_frac_native_gt_addback"] = R.paired_t([J["seeds"][s]["N_vs_B"][k]["frac_gt_addback"] for s in seeds])
    # pooled common-pair differences: which pairs drive the mean
    cr = np.array(common_rows)
    d = cr[:, 1]
    o = np.argsort(-np.abs(d))
    tot = d.sum()
    top = []
    for j in o[:15]:
        top.append(dict(seed=int(cr[j, 0]), d=cr[j, 1], dWDM=cr[j, 2], dCDM=cr[j, 3], lr_N=cr[j, 4], lr_B=cr[j, 5], nfof_W=cr[j, 6], nfof_C=cr[j, 7],
                        fW_native60=cr[j, 8], fW_addback=cr[j, 9], fC_native60=cr[j, 10], fC_addback=cr[j, 11]))
    # how many of the largest-|d| pairs must be removed before mean(d) changes sign / falls below 1 sem
    srt = d[o]
    k_flip = None
    for k in range(1, len(srt)):
        if np.sign(srt[k:].mean()) != np.sign(tot) or srt[k:].mean() == 0:
            k_flip = k
            break
    J["common_pairs_pooled"] = dict(n=int(len(d)), mean_d=float(d.mean()), median_d=float(np.median(d)), describe=R.describe(d),
                                    frac_zero=float((np.abs(d) < 1e-12).mean()),
                                    mean_d_WDM=float(cr[:, 2].mean()), mean_d_CDM=float(cr[:, 3].mean()),
                                    share_top10=float(srt[:10].sum() / tot), share_top50=float(srt[:50].sum() / tot),
                                    share_top1pct=float(srt[:max(1, len(d) // 100)].sum() / tot),
                                    n_remove_to_flip_sign=k_flip, top15=top,
                                    mean_d_trim05=R.trimmed_mean(d, 0.05), mean_d_trim10=R.trimmed_mean(d, 0.10),
                                    mean_d_given_nonzero=float(d[np.abs(d) >= 1e-12].mean()) if (np.abs(d) >= 1e-12).any() else None,
                                    frac_d_nonzero=float((np.abs(d) >= 1e-12).mean()))
    R.dump(os.path.join(R.OUT, "m31_nmin60_tails.json"), J)
    # figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
        cols = dict(A="#555555", N="#1f77b4", B="#d62728", N20="#bbbbbb")
        for k in ("A", "N", "B"):
            x = np.sort(np.concatenate(pooled[k]))
            y = np.arange(1, len(x) + 1) / len(x)
            ax[0].plot(x, y, color=cols[k], label=f"{k} ({J['meta']['samples'][k]})", lw=1.2)
            ax[1].plot(x, 1 - y, color=cols[k], lw=1.2)
        ax[0].set_xlim(-0.6, 0.1); ax[0].set_ylim(0, 0.2); ax[0].set_xlabel("ln r"); ax[0].set_ylabel("ECDF (lower tail)"); ax[0].legend(fontsize=6)
        ax[1].set_xlim(0.0, 1.0); ax[1].set_yscale("log"); ax[1].set_ylim(1e-3, 1); ax[1].set_xlabel("ln r"); ax[1].set_ylabel("1 - ECDF (upper tail)")
        xs = np.arange(len(STATS))
        for k, off, c in (("N_minus_A", -0.12, cols["N"]), ("B_minus_A", 0.12, cols["B"])):
            m = [tests[st][k]["mean"] for st in STATS]
            e = [tests[st][k]["sem"] for st in STATS]
            ax[2].errorbar(xs + off, m, e, fmt="o", color=c, label=k.replace("_", " "))
        ax[2].axhline(0, color="k", lw=0.6); ax[2].set_xticks(xs); ax[2].set_xticklabels(STATS, fontsize=7)
        ax[2].set_ylabel("ten-seed mean difference (ln)"); ax[2].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(R.OUT, "m31_nmin60_tails.png"), dpi=130)
    except Exception as ex:  # figure is optional
        log("figure failed", ex)
    log("written")


if __name__ == "__main__":
    main()

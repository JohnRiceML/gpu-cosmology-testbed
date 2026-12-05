#!/usr/bin/env python
r"""Merger-timing agreement between CDM-WDM twin satellites (paper v5.2, Section 6.3 pairs).

For the counted satellite pairs of sub_same_objects (pre-infall FoF window; partner must sit in the
twin host), compare the first-infall scale factor a_infall of the two twins: differences in
snapshots and in cosmic time, the fraction infalling within one snapshot spacing, and whether the
post-infall retention double ratio (excl_a1 / excl_pre, WDM over CDM) depends on the difference in
time since infall. Read-only on the run directories.

v5.2b (round 3): every retention interval now uses the Table 6/7 estimator es.combined_median with one
group per seed and the paired host index as resampling unit (128^3/L20: hierarchical, seeds then hosts
within seed; L40: object and host-block bootstrap, the wider), replacing the flat seed x host bootstrap
of v5.2 (es.double_ratio with units seed*1000 + host). Point values (medians, means) are unchanged.
Spearman now uses average ranks for ties (dt = 0 for 39-44 per cent of pairs); the v5.2 tie-breaking-by-
order value is kept as spearman_lr_vs_dt_argsort_v52. Every cell is also split by match method
('by_match': ids = particle-ID matched, fallback = Lagrangian fallback). The v5.2 outputs stay in
C:\cosmo-runs\analysis_timing (regenerate them with the v5.2 version of this script); the v5.2b outputs
go to C:\cosmo-runs\analysis_v52\timing. Diagnosis of the Spearman sign: analysis/v52/satellites_timing.py.

    python timing_check.py [--root C:\cosmo-runs\exp-3d] [--out C:\cosmo-runs\analysis_v52\timing]
"""
import argparse, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v3d"))
from v51lib import d3, estimators as es  # noqa: E402
from v3dlib import io as io3  # noqa: E402

OM, OL, H = 0.3, 0.7, 0.7
T_H = 9.7779 / H                                   # 1/H0 in Gyr
DLNA_SNAP = math.log(10) / 31                       # science snapshots: 32 log-spaced in a from 0.1 to 1


def t_of_a(a):
    a = np.asarray(a, float)
    return 2 / (3 * math.sqrt(OL)) * np.arcsinh(np.sqrt(OL / OM) * a ** 1.5) * T_H


def _corr(rx, ry):
    rx = rx - rx.mean(); ry = ry - ry.mean()
    d = math.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def spearman_argsort(x, y):
    """v5.2 version: ties broken by array order."""
    return _corr(np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float))


def avg_rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x)); r[o] = np.arange(len(x), dtype=float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def spearman(x, y):
    """Spearman rho with average ranks for ties."""
    return _corr(avg_rank(x), avg_rank(y))


def retention(lr, seed, unit):
    """Table 7 estimator (es.combined_median): one group per seed, units = paired host index."""
    g = [(lr[seed == s], unit[seed == s], None) for s in np.unique(seed)]
    return es.combined_median(g, None, d3.Cfg.n_boot)


def timing_block(aw, ac):
    dsnap = np.log(aw / ac) / DLNA_SNAP
    dt = t_of_a(aw) - t_of_a(ac)
    if len(aw) == 0:
        return dict(n=0)
    return dict(n=int(len(aw)), frac_within_1_snap=float((np.abs(dsnap) <= 1.0 + 1e-6).mean()), frac_same_snap=float((np.abs(dsnap) < 0.5).mean()),
                frac_wdm_later=float((dt > 0).mean()), frac_wdm_earlier=float((dt < 0).mean()), frac_absdt_gt_1gyr=float((np.abs(dt) > 1).mean()),
                median_dt_gyr=float(np.median(dt)), p16_dt=float(np.percentile(dt, 16)), p84_dt=float(np.percentile(dt, 84)))


def suite(root, tag):
    names = {"L20": [(f"cdm_s{s}", f"{m}_s{s}", s) for s in range(42, 47) for m in ("wdm300", "wdm1000", "wdm3000")],
             "L40": [("cdm_L40", f"{m}_L40", 42) for m in ("wdm300", "wdm1000", "wdm3000")]}[tag]
    cache = {}
    for cn, wn, seed in names:
        if cn not in cache:
            cache = {cn: io3.load(os.path.join(root, cn, "finder"), cn)}
        yield seed, cache[cn], io3.load(os.path.join(root, wn, "finder"), wn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\cosmo-runs\exp-3d")
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52\timing")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = d3.Cfg()
    res, lines = {}, []
    P = lines.append
    P("Merger (infall) timing of CDM-WDM twin satellites. Pairs: counted satellite pairs of Section 6.3 (pre-infall FoF window,")
    P("partner inside the twin host). dt = t_infall(WDM) - t_infall(CDM) in Gyr (positive: WDM falls in later).")
    P(f"One snapshot spacing = dln a {DLNA_SNAP:.4f}. Retention r_ret = (excl_a1/excl_pre)_W / (excl_a1/excl_pre)_C.")
    P("")
    for tag in ("L20", "L40"):
        pooled = {}
        for seed, C, W in suite(a.root, tag):
            out = d3.sub_same_objects(C, W, cfg, f"timing|{tag}|{seed}")
            o = out["_obj"]
            wa, cb = o["w_branch"], o["c_branch"]
            aw, ac = W.b_ainf[wa], C.b_ainf[cb]
            ok = (aw > 0) & (ac > 0) & np.isfinite(o["excl_a1_over_excl_pre"])
            m = f"{W.mhm:g}"
            d = pooled.setdefault(m, dict(aw=[], ac=[], lr=[], u=[], ids=[], sd=[]))
            d["aw"].append(aw[ok]); d["ac"].append(ac[ok]); d["lr"].append(o["excl_a1_over_excl_pre"][ok])
            d["u"].append(o["units"][ok]); d["ids"].append(o["ids"][ok]); d["sd"].append(np.full(int(ok.sum()), seed))
        res[tag] = {}
        P(f"== {tag} ({'128^3, seeds 42-46 pooled' if tag == 'L20' else '256^3, seed 42'})")
        for m in sorted(pooled, key=float):
            d = {k: np.concatenate(v) for k, v in pooled[m].items()}
            aw, ac, lr, u, ids, sd = d["aw"], d["ac"], d["lr"], d["u"], d["ids"], d["sd"]
            n = len(aw)
            if n < 5:
                P(f"  M_hm {m}: {n} pairs (too few)"); continue
            dsnap = np.log(aw / ac) / DLNA_SNAP
            dt = t_of_a(aw) - t_of_a(ac)
            # time since infall difference: (t0 - t_W) - (t0 - t_C) = -dt
            tsince_c = t_of_a(1.0) - t_of_a(ac)
            same = np.abs(dsnap) <= 1.0 + 1e-6
            r = dict(n=n, frac_ids=float(ids.mean()),
                     frac_within_1_snap=float(same.mean()), frac_same_snap=float((np.abs(dsnap) < 0.5).mean()),
                     frac_wdm_later=float((dt > 0).mean()), frac_wdm_earlier=float((dt < 0).mean()),
                     median_dt_gyr=float(np.median(dt)), p16_dt=float(np.percentile(dt, 16)), p84_dt=float(np.percentile(dt, 84)),
                     frac_absdt_gt_1gyr=float((np.abs(dt) > 1).mean()), median_tsince_cdm_gyr=float(np.median(tsince_c)),
                     spearman_lr_vs_dt=spearman(lr, dt), spearman_lr_vs_dt_argsort_v52=spearman_argsort(lr, dt),
                     n_ids=int(ids.sum()), n_fallback=int((~ids).sum()), n_within_1_snap=int(same.sum()),
                     bootstrap="es.combined_median: seeds then host units within seed (one box: object and host-block, wider)")
            r["retention_all"] = retention(lr, sd, u)
            r["retention_within_1_snap"] = retention(lr[same], sd[same], u[same])
            r["retention_ids_within_1_snap"] = retention(lr[same & ids], sd[same & ids], u[same & ids])
            bm = {}
            for mname, mk in (("ids", ids), ("fallback", ~ids)):
                b = timing_block(aw[mk], ac[mk])
                b["retention_all"] = retention(lr[mk], sd[mk], u[mk])
                b["retention_within_1_snap"] = retention(lr[mk & same], sd[mk & same], u[mk & same])
                b["spearman_lr_vs_dt"] = spearman(lr[mk], dt[mk]) if mk.sum() >= 5 else None
                bm[mname] = b
            r["by_match"] = bm
            # linear fit lr = b0 + b1 * dt (dt>0: WDM fell in later -> less time to be stripped)
            A = np.vstack([np.ones(n), dt]).T
            b, *_ = np.linalg.lstsq(A, lr, rcond=None)
            r["fit_lr_on_dt"] = dict(intercept_ratio=float(math.exp(b[0])), slope_per_gyr=float(b[1]))
            res[tag][m] = r
            f = lambda q: f"{q['ratio']:.3f} [{q['lo']:.3f},{q['hi']:.3f}] mean {q['gmean']:.3f} (n={q['n']})" if q.get("ratio") else q.get("status")
            P(f"  M_hm {m}: {n} pairs (ID-matched {100 * r['frac_ids']:.0f}%), CDM median time since infall {r['median_tsince_cdm_gyr']:.1f} Gyr")
            P(f"     infall: same snapshot {100 * r['frac_same_snap']:.0f}%, within 1 snapshot {100 * r['frac_within_1_snap']:.0f}%, "
              f"WDM later {100 * r['frac_wdm_later']:.0f}% / earlier {100 * r['frac_wdm_earlier']:.0f}%, |dt| > 1 Gyr {100 * r['frac_absdt_gt_1gyr']:.0f}%")
            P(f"     dt median {r['median_dt_gyr']:+.2f} Gyr (16-84%: {r['p16_dt']:+.2f} to {r['p84_dt']:+.2f})")
            P(f"     retention double ratio: all {f(r['retention_all'])}")
            P(f"                             infall within 1 snapshot {f(r['retention_within_1_snap'])}")
            P(f"                             same, ID-matched only {f(r['retention_ids_within_1_snap'])}")
            for mname in ("ids", "fallback"):
                b = bm[mname]
                if b["n"] == 0:
                    P(f"     {mname}: 0 pairs"); continue
                P(f"     {mname:8s} n={b['n']}: within 1 snapshot {100 * b['frac_within_1_snap']:.0f}%, |dt| > 1 Gyr {100 * b['frac_absdt_gt_1gyr']:.0f}%; "
                  f"retention all {f(b['retention_all'])}; synchronous {f(b['retention_within_1_snap'])}"
                  + (f"; Spearman {b['spearman_lr_vs_dt']:+.2f}" if b["spearman_lr_vs_dt"] is not None else ""))
            P(f"     Spearman(ln r_ret, dt) = {r['spearman_lr_vs_dt']:+.2f} (v5.2 tie-by-order: {r['spearman_lr_vs_dt_argsort_v52']:+.2f}); fit ln r_ret = b0 + b1 dt: exp(b0) = {r['fit_lr_on_dt']['intercept_ratio']:.3f}, b1 = {r['fit_lr_on_dt']['slope_per_gyr']:+.3f} per Gyr")
        P("")
    open(os.path.join(a.out, "timing_report.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(res, open(os.path.join(a.out, "timing_results.json"), "w"), indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

# ARCHIVED v5.2 version of analysis/v51/timing_check.py (produced C:\cosmo-runs\analysis_timing\timing_results.json
# cited by paper_v52 / audit_v52 key TIM). Run from analysis/v51 with PYTHONPATH including that folder,
# e.g. python ../v52/timing_check_v52_original.py --out C:\cosmo-runs\analysis_timing . Superseded by timing_check.py (v5.2b).
#!/usr/bin/env python
r"""Merger-timing agreement between CDM-WDM twin satellites (paper v5.2, Section 6.3 pairs).

For the counted satellite pairs of sub_same_objects (pre-infall FoF window; partner must sit in the
twin host), compare the first-infall scale factor a_infall of the two twins: differences in
snapshots and in cosmic time, the fraction infalling within one snapshot spacing, and whether the
post-infall retention double ratio (excl_a1 / excl_pre, WDM over CDM) depends on the difference in
time since infall. Read-only on the run directories.

    python timing_check.py [--root C:\cosmo-runs\exp-3d] [--out C:\cosmo-runs\analysis_timing]
"""
import argparse, json, math, os, sys
import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v51")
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


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float); ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    return float((rx * ry).sum() / math.sqrt((rx * rx).sum() * (ry * ry).sum()))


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
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_timing")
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
            d = pooled.setdefault(m, dict(aw=[], ac=[], lr=[], u=[], ids=[]))
            d["aw"].append(aw[ok]); d["ac"].append(ac[ok]); d["lr"].append(o["excl_a1_over_excl_pre"][ok])
            d["u"].append(seed * 1000 + o["units"][ok]); d["ids"].append(o["ids"][ok])
        res[tag] = {}
        P(f"== {tag} ({'128^3, seeds 42-46 pooled' if tag == 'L20' else '256^3, seed 42'})")
        for m in sorted(pooled, key=float):
            d = {k: np.concatenate(v) for k, v in pooled[m].items()}
            aw, ac, lr, u, ids = d["aw"], d["ac"], d["lr"], d["u"], d["ids"]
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
                     spearman_lr_vs_dt=spearman(lr, dt))
            one = np.ones(n)
            r["retention_all"] = es.double_ratio(np.exp(lr), one, one, one, None, cfg.n_boot, u)
            r["retention_within_1_snap"] = es.double_ratio(np.exp(lr[same]), one[same], one[same], one[same], None, cfg.n_boot, u[same])
            r["retention_ids_within_1_snap"] = es.double_ratio(np.exp(lr[same & ids]), one[same & ids], one[same & ids], one[same & ids], None, cfg.n_boot, u[same & ids])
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
            P(f"     Spearman(ln r_ret, dt) = {r['spearman_lr_vs_dt']:+.2f}; fit ln r_ret = b0 + b1 dt: exp(b0) = {r['fit_lr_on_dt']['intercept_ratio']:.3f}, b1 = {r['fit_lr_on_dt']['slope_per_gyr']:+.3f} per Gyr")
        P("")
    open(os.path.join(a.out, "timing_report.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(res, open(os.path.join(a.out, "timing_results.json"), "w"), indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

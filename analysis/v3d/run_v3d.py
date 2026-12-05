#!/usr/bin/env python
"""3D cross-check of the WDM mass-definition shift, from subfind3d catalogues.

    python analysis/v3d/run_v3d.py [--root C:\\cosmo-runs\\exp-3d] [--out <root>\\analysis_3d]
                                   [--v4 D:\\cosmo-runs\\experiments\\exp-v4\\analysis_v4\\results_v4.json]
                                   [--seed 20261129] [--n-boot 1000] [--allow-incomplete]

Runs are the directories <root>/<run>/finder with FINDER_DONE.json (or any catalogued run with
--allow-incomplete, using its latest snapshot). Suites = runs with the same (seed, n_side, box):
one CDM run (M_hm = 0 in the header) and its WDM runs, each analysed against the CDM run.
Outputs: results_3d.json, summary_3d.txt and CSV tables (per_object, window, quantiles, curves,
fits, compare_2d_3d, throughput).
"""
import argparse, csv, datetime, glob, json, math, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from v3dlib import compare, core, io


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def r4(v):
    if v is None or isinstance(v, (str, bool)):
        return v
    v = float(v)
    return float(f"{v:.4g}") if math.isfinite(v) else None


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else (r4(v) if isinstance(v, float) else v) for v in r])


def throughput(finder):
    p = os.path.join(finder, "stream_log.csv")
    if not os.path.isfile(p):
        return None
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    num = lambda k: np.array([float(r[k]) if r.get(k) not in (None, "") else np.nan for r in rows])
    wall, cpu, util, lag, t_end = num("wall_s"), num("cpu_s"), num("cpu_util"), num("lag_s"), num("unix_time")
    done_mtime = t_end - wall - lag            # when the sim finished writing each snapshot
    sim_span = float(np.nanmax(done_mtime) - np.nanmin(done_mtime)) if len(rows) > 1 else 0.0
    out = dict(n_snapshots=len(rows), wall_s_total=float(np.nansum(wall)), wall_s_median=float(np.nanmedian(wall)),
               wall_s_max=float(np.nanmax(wall)), wall_s_last=float(wall[-1]), cpu_s_total=float(np.nansum(cpu)),
               cpu_util_mean_weighted=float(np.nansum(cpu) / (np.nansum(wall) * (os.cpu_count() or 16))),
               cpu_util_median=float(np.nanmedian(util)), lag_s_median=float(np.nanmedian(lag)), lag_s_max=float(np.nanmax(lag)),
               sim_span_s=sim_span, deleted=int(sum(int(r.get("deleted") or 0) for r in rows)))
    done = os.path.join(finder, "FINDER_DONE.json")
    if os.path.isfile(done):
        with open(done, encoding="utf-8") as f:
            d = json.load(f)
        fin = d.get("finished_unix")
        if fin:
            out["finder_tail_after_last_snapshot_s"] = float(fin - np.nanmax(done_mtime))
        out["tree_s"] = (d.get("trees") or {}).get("seconds")
    # serial (sim then finder) vs overlapped wall time for this run
    tail = out.get("finder_tail_after_last_snapshot_s", float(wall[-1]))
    serial = sim_span + out["wall_s_total"]
    overlapped = sim_span + tail
    out.update(serial_estimate_s=serial, overlapped_s=overlapped, overlap_speedup=serial / overlapped if overlapped > 0 else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\cosmo-runs\exp-3d")
    ap.add_argument("--out", default=None)
    ap.add_argument("--v4", default=r"D:\cosmo-runs\experiments\exp-v4\analysis_v4\results_v4.json")
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-fit", type=int, default=50)
    ap.add_argument("--no-fit", action="store_true")
    ap.add_argument("--allow-incomplete", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, "analysis_3d")
    os.makedirs(out, exist_ok=True)
    cfg = core.Config(seed=a.seed, n_boot=a.n_boot, n_boot_fit=a.n_boot_fit, do_fit=not a.no_fit)
    if a.allow_incomplete:
        runs = {os.path.basename(os.path.dirname(f)): f for f in sorted(glob.glob(os.path.join(a.root, "*", "finder"))) if glob.glob(os.path.join(f, "catalogs", "cat_*.json"))}
    else:
        runs = io.discover(a.root)
    log("runs:", runs)
    models = {}
    for name, f in runs.items():
        try:
            models[name] = io.load(f, name)
        except Exception as e:  # report, continue with the others
            log(f"skip {name}: {e}")
    suites = {}
    for name, M in models.items():
        import re
        btag = "v5" if re.search(r"_s\d+|_L\d+|_v5$", name) else "v4"   # v5-binary runs are named *_s<seed> / *_L40 (RUNS_v5.md)
        suites.setdefault((M.seed, M.n_side, round(M.box, 6), btag), []).append(M)
    h2 = compare.load_2d(a.v4) if os.path.isfile(a.v4) else {}
    res = dict(meta=dict(created=datetime.datetime.now().isoformat(timespec="seconds"), root=a.root, v4=a.v4, config=cfg.as_dict(),
                         argv=sys.argv, runs={k: v.finder for k, v in models.items()}), suites={}, throughput={})
    for name, M in models.items():
        res["throughput"][name] = throughput(M.finder)
    for key, ms in sorted(suites.items()):
        cdm = [m for m in ms if m.is_cdm]
        if len(cdm) != 1:
            log(f"suite {key}: need exactly one CDM run, have {[m.name for m in cdm]}")
            continue
        C = cdm[0]
        label = f"seed{key[0]}_n{key[1]}_L{key[2]:g}_{key[3]}"
        sres = dict(cdm=C.name, n_side=C.n_side, box=C.box, seed=C.seed, binary=key[3], a_final=C.a, models={})
        for W in sorted((m for m in ms if not m.is_cdm), key=lambda m: m.mhm):
            if abs(W.a - C.a) > 1e-3:
                log(f"{W.name}: final a {W.a} differs from CDM {C.a}; skipped")
                continue
            log(f"suite {label}: {W.name} (M_hm = {W.mhm:g}) vs {C.name}")
            try:
                r = core.analyse_pair(C, W, cfg)
            except Exception as e:   # v5: e.g. a lean run without ID maps; report and continue
                log(f"{W.name}: analysis failed: {e.__class__.__name__}: {e}")
                continue
            r["M_hm_ref128"] = W.mhm / ((W.n_side / 128.0) ** 3 * (20.0 / W.box) ** 3)   # v5: same particle mass at 256^3/L40
            sres["models"][f"{W.mhm:g}"] = r
        res["suites"][label] = sres
    # comparison with 2D and verdict (per suite)
    cmp_rows = []
    for label, s in res["suites"].items():
        for m, r in s["models"].items():
            for row in compare.rows_for_model(h2, r, m):
                cmp_rows.append((label,) + row)
        s["verdict"] = compare.verdict(s["models"], h2)
    res["resolution"] = resolution(res)
    res["headline"] = {label: dict(verdict=s["verdict"]["summary"], cases=s["verdict"]["cases"]) for label, s in res["suites"].items()}
    with open(os.path.join(out, "results_3d.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    write_tables(res, cmp_rows, out)
    write_summary(res, cmp_rows, out)
    log("wrote", out)


RES_Q = [("field excl/FoF same objects", ("per_object", "field_same_objects_fof_window", "excl_over_fof"), "ratio"),
         ("field incl/FoF same objects", ("per_object", "field_same_objects_fof_window", "incl_over_fof"), "ratio"),
         ("field M200c/FoF same objects", ("per_object", "field_same_objects_fof_window", "m200c_over_fof"), "ratio"),
         ("field FoF shift", ("per_object", "field", "fof", "window"), "median"),
         ("field excl shift", ("per_object", "field", "excl", "window"), "median"),
         ("satellite excl M_peak shift", ("per_object", "sub", "excl", "window"), "median"),
         ("field window ratio excl own", ("window", "field", "excl"), "ratio"),
         ("field window ratio excl partner", ("window", "field", "excl_partner"), "ratio"),
         ("field M50/M_hm FoF", ("quantiles", "field", "fof", "M50"), "best"),
         ("field M50/M_hm excl", ("quantiles", "field", "excl", "M50"), "best")]


def resolution(res):
    """Same physical model (M_hm in 128^3 particle masses) at different n_side: rows per quantity."""
    by = {}
    for label, s in res["suites"].items():
        for m, r in s["models"].items():
            by.setdefault(round(r["M_hm_ref128"]), {})[label] = (label, r)   # v5: key by suite (seeds, L40 would collide on n_side)
    rows = []
    for mref, d in sorted(by.items()):
        if len(d) < 2:
            continue
        for q, path, key in RES_Q:
            row = dict(M_hm_ref128=mref, quantity=q)
            for n, (label, r) in sorted(d.items()):
                v = compare._g(r, *path) or {}
                err = v.get("err")
                if err is None and v.get("hi") is not None and v.get("lo") is not None:
                    err = 0.5 * (v["hi"] - v["lo"])
                row[f"{n}"] = v.get(key); row[f"{n}_err"] = err; row[f"{n}_n"] = v.get("n")
            rows.append(row)
    return rows


def write_tables(res, cmp_rows, out):
    po, wi, qu, cu, fi = [], [], [], [], []
    for label, s in res["suites"].items():
        for m, r in s["models"].items():
            for samp in ("field", "sub"):
                for d, v in r["per_object"].get(samp, {}).items():
                    if not isinstance(v, dict) or "window" not in v:
                        continue
                    for which in ["window", "above_complete"]:
                        x = v[which]
                        po.append([label, m, samp, d, which, x.get("n"), x.get("median"), x.get("err"), x.get("lo"), x.get("hi"), x.get("frac_w_gt_c"),
                                   x.get("x_lo"), x.get("x_hi")])
                    for b in v["bins"]:
                        po.append([label, m, samp, d, f"bin_{b['x_lo']:.3g}_{b['x_hi']:.3g}", b.get("n"), b.get("median"), b.get("err"), b.get("lo"), b.get("hi"),
                                   b.get("frac_w_gt_c"), b["x_lo"], b["x_hi"]])
            for key in ("field_same_objects_fof_window", "sub_same_objects_excl_window"):
                so = r["per_object"].get(key, {})
                for d, x in so.items():
                    if isinstance(x, dict):
                        po.append([label, m, key, d, "window", x.get("n"), x.get("median", x.get("ratio")), x.get("err"), x.get("lo"), x.get("hi"), x.get("frac_w_gt_c"), None, None])
            for samp, defs in r["window"].items():
                for d, x in defs.items():
                    wi.append([label, m, samp, d, x["ratio"], x["err"], x["n_cdm"], x["n_wdm"], x["x_lo"], x["x_hi"], x["truncated_at_completeness"]])
            for samp, defs in r["quantiles"].items():
                for d, q in defs.items():
                    for lev, x in q.items():
                        qu.append([label, m, samp, d, lev, x.get("status"), x.get("best"), x.get("lo"), x.get("hi"), x.get("lo95"), x.get("hi95"), x.get("frac_bracketed")])
            for samp, defs in r["curves"].items():
                for d, c in defs.items():
                    for i in range(len(c["x"])):
                        if c["n_cdm"][i] or c["n_wdm"][i]:
                            cu.append([label, m, samp, d, c["x"][i], c["x_lo"][i], c["x_hi"][i], c["n_cdm"][i], c["n_wdm"][i], c["ratio"][i], c["err"][i]])
            for samp, defs in r.get("fit", {}).items():
                for d, f in defs.items():
                    fi.append([label, m, samp, d, f.get("status"), f.get("M50"), f.get("M50_lo"), f.get("M50_hi"), f.get("s"), f.get("beta"), f.get("chi2"), f.get("dof"), f.get("chi2_p")])
    write_csv(os.path.join(out, "per_object.csv"), ["suite", "M_hm", "sample", "definition", "selection", "n", "median_W_over_C", "err", "p16", "p84", "frac_W_gt_C", "x_lo", "x_hi"], po)
    write_csv(os.path.join(out, "window.csv"), ["suite", "M_hm", "sample", "definition", "ratio", "err", "n_cdm", "n_wdm", "x_lo", "x_hi", "truncated"], wi)
    write_csv(os.path.join(out, "quantiles.csv"), ["suite", "M_hm", "sample", "definition", "level", "status", "M_over_Mhm", "lo", "hi", "lo95", "hi95", "frac_bracketed"], qu)
    write_csv(os.path.join(out, "curves.csv"), ["suite", "M_hm", "sample", "definition", "x", "x_lo", "x_hi", "n_cdm", "n_wdm", "ratio", "err"], cu)
    write_csv(os.path.join(out, "fits.csv"), ["suite", "M_hm", "sample", "definition", "status", "M50", "M50_lo", "M50_hi", "s", "beta", "chi2", "dof", "p"], fi)
    rr = res.get("resolution", [])
    if rr:
        keys = list(dict.fromkeys(k for r in rr for k in r))
        write_csv(os.path.join(out, "resolution.csv"), keys, [[r.get(k) for k in keys] for r in rr])
    write_csv(os.path.join(out, "compare_2d_3d.csv"), ["suite", "quantity", "M_hm", "value_2d", "err_2d", "n_2d", "value_3d", "err_3d", "n_3d", "note"], cmp_rows)
    tp = [[k] + [v.get(c) for c in ("n_snapshots", "wall_s_median", "wall_s_max", "wall_s_total", "cpu_util_mean_weighted", "cpu_util_median",
                                    "lag_s_median", "lag_s_max", "sim_span_s", "finder_tail_after_last_snapshot_s", "tree_s", "serial_estimate_s",
                                    "overlapped_s", "overlap_speedup", "deleted")]
          for k, v in res["throughput"].items() if v]
    write_csv(os.path.join(out, "throughput.csv"), ["run", "n_snapshots", "wall_s_median", "wall_s_max", "wall_s_total", "cpu_util_weighted", "cpu_util_median",
                                                     "lag_s_median", "lag_s_max", "sim_span_s", "finder_tail_s", "tree_s", "serial_estimate_s", "overlapped_s",
                                                     "overlap_speedup", "snapshots_deleted"], tp)


def f3(v, e=None):
    if v is None:
        return "   n/a      "
    return f"{v:6.3f} +/- {e:5.3f}" if e is not None else f"{v:6.3f}        "


def write_summary(res, cmp_rows, out):
    L = ["3D cross-check of the WDM mass-definition shift", "=" * 48, f"created {res['meta']['created']}", ""]
    c = res["meta"]["config"]
    L.append(f"window: geometric-mean mass {c['window'][0]:.2f}-{c['window'][1]:.2f} M_hm (and >= {c['m_complete']:.0f} particles); "
             f"completeness cut {c['m_complete']:.0f} particles; bins {c['dex']} dex; bootstrap {c['n_boot']}; field unit = {c['npatch']}^3 sub-cubes, "
             f"satellites unit = host pair (CDM n_fof >= {c['host_min']:.0f})")
    L.append("")
    for label, s in res["suites"].items():
        L.append(f"suite {label}: CDM run {s['cdm']}, a_final = {s['a_final']}")
        for m, r in s["models"].items():
            L.append(f"  M_hm = {m} m_p ({r['M_hm_mass']:.3g} Msun/h), run {r['run_wdm']}: groups CDM {r['n_groups']['cdm']} WDM {r['n_groups']['wdm']}; "
                     f"Wang-White M_lim = {r['m_lim_wang_white_particles']:.0f} particles ({r['m_lim_wang_white_particles'] / float(m):.2f} M_hm)")
            fm, sm, pa = r["field_matching"], r["sub_matching"], r["pairing"]
            L.append(f"    field matching: {fm.get('frac_matched_ge_complete')} of WDM groups >= completeness matched; tracer vs particle pairing agree {fm.get('agree_tracer_vs_particle_ge_complete')}")
            L.append(f"    hosts: {pa['n_paired']}/{pa['n_cdm_hosts']} paired; satellites WDM {sm['n_wdm_sats']} CDM {sm['n_cdm_sats']}; matched {sm.get('frac_matched')}; partner counted {sm.get('frac_partner_counted_sat')}")
        L.append("")
        L.append("  Verdict lines:")
        L += ["  " + x for x in s["verdict"]["lines"]]
        L += ["  " + x for x in s["verdict"]["summary"]]
        L.append("")
    L.append("2D v4 versus 3D (value +/- bootstrap error)")
    L.append(f"{'quantity':72s} {'M_hm':>6s}  {'2D':>16s}  {'3D':>16s}  n3D")
    for row in cmp_rows:
        label, q, m, v2, e2, n2, v3, e3, n3, note = row
        if v2 is None and v3 is None:
            continue
        L.append(f"{q:72s} {m:>6s}  {f3(v2, e2)}  {f3(v3, e3)}  {'' if n3 is None else int(n3)} {note}")
    L.append("")
    if res.get("resolution"):
        L.append("Resolution check (same physical model; M_hm in 128^3 particle masses)")
        for r in res["resolution"]:
            cols = [k for k in r if k.startswith("seed") and not k.endswith(("_err", "_n"))]
            L.append(f"  M_hm_ref128={r['M_hm_ref128']:>5} {r['quantity']:36s} " + "  ".join(f"{c}: {f3(r[c], r.get(c + '_err'))}" for c in cols))
        L.append("")
    L.append("Throughput (finder, per run)")
    for k, v in res["throughput"].items():
        if v:
            L.append(f"  {k}: {v['n_snapshots']} snapshots, median {v['wall_s_median']:.1f} s (max {v['wall_s_max']:.1f}) per snapshot, CPU util {v['cpu_util_mean_weighted']:.2f} of all cores while busy, "
                     f"median lag behind sim {v['lag_s_median']:.1f} s, sim span {v['sim_span_s']:.0f} s, finder tail after last snapshot {v.get('finder_tail_after_last_snapshot_s', float('nan')):.0f} s, "
                     f"overlap speed-up {v['overlap_speedup']:.3f}" if v.get("overlap_speedup") else f"  {k}: {v}")
    with open(os.path.join(out, "summary_3d.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

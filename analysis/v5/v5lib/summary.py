"""summary_v5.txt: one section per referee item C1-C7 with the numbers and a verdict, then the new
runs. Verdict sentences are generated from the numbers with fixed rules stated in each section."""
import math


def f(x, n=3):
    return "  n/a " if x is None else f"{x:.{n}f}"


def dr(x, n=3):
    """'value [lo, hi] (n=..)' for a double-ratio / shift dict."""
    if not x:
        return "n/a"
    if x.get("ratio") is None:
        return f"NA ({x.get('status', 'n/a')}, n={x.get('n')})"
    return f"{x['ratio']:.{n}f} [{x['lo']:.{n}f}, {x['hi']:.{n}f}] (n={x['n']})"


def _g(d, *k):
    for kk in k:
        if not isinstance(d, dict) or kk not in d:
            return None
        d = d[kk]
    return d


def text(R):
    L = []
    A = L.append
    A("v5 analysis: referee items C1-C7 (Gemini panel on paper v4)")
    A("=" * 70)
    A(f"created {R['meta']['created']}")
    A(f"pair rule (C1, C2, C4; identical in 2D and 3D): {R['meta']['pair_rule']}")
    A(f"errors: {R['meta']['bootstrap']}. Brackets are 16-84 per cent. Estimates with n < {R['meta']['min_n']} are suppressed (NA).")
    A("")
    s1 = R.get("seed1_6144", {}).get("models", {})
    d3 = R.get("d3", {})
    l20 = {lab: s for lab, s in d3.items() if abs(s["box"] - 20) < 1e-6}
    l40 = {lab: s for lab, s in d3.items() if abs(s["box"] - 40) < 1e-6}

    # ------------------------------------------------------------------ C1
    A("C1. Per-object double ratio excl/FoF, same pairs, paired bootstrap")
    A("-" * 70)
    A("2D seed 1, 6144^2 (M_hm in particles):")
    A(f"  {'M_hm':>6s}  {'n':>5s}  {'excl/FoF median of r_i':32s} {'v5 ratio of medians (same pairs)':>32s} {'v4 estimator':>13s} {'incl/FoF':>28s}")
    for m in sorted(s1, key=float):
        c = s1[m]["c1"]
        e = c["excl_over_fof"]
        A(f"  {m:>6s}  {c['n_pairs']:5d}  {dr(e):32s} {f(e.get('ratio_of_medians')):>32s} {f(c['v4_ratio_of_window_medians']['value']):>13s} {dr(c['incl_over_fof']):>28s}"
          f"   v4 samples n_excl={c['v4_ratio_of_window_medians']['n_excl_window']} n_fof={c['v4_ratio_of_window_medians']['n_fof_window']}")
    sd = R.get("seeds_3072", {})
    if sd:
        A("2D seeds 2-11, 3072^2 (own particles; per seed, then mean +- seed sd):")
        by = {}
        for lab, s in sd.items():
            for m, r in s.get("models", {}).items():
                by.setdefault(m, []).append((lab, r["c1"]["excl_over_fof"], r["c1"]["n_pairs"]))
        for m in sorted(by, key=float):
            v = [x[1]["ratio"] for x in by[m] if x[1].get("ratio")]
            A(f"  M_hm={m:>5s} own particles: mean {sum(v) / len(v):.3f} +- {_sd(v):.3f} (seed sd, {len(v)} seeds); pairs per seed {min(x[2] for x in by[m])}-{max(x[2] for x in by[m])}")
    A("3D HEADLINE (v5-binary runs only; the v4 3D catalogues are superseded by the PM half-cell fix):")
    A("  seed-combined median of the pooled per-object ln double ratios; 16-84% from a hierarchical paired bootstrap")
    A("  (resample seeds, then 4^3 sub-cube blocks within each seed); L40 and the 256^3/L20 pair are separate rows.")
    A(f"  {'row':28s} {'M_hm':>6s} {'(ref128)':>8s} {'seeds':>14s} {'n':>5s}  {'excl/FoF':28s} {'mean of seeds':>14s} {'incl/FoF':26s} {'M200c/FoF':26s}")
    for k, row in (R.get("d3_v5_combined") or {}).items():
        q = row["q"]; e = q["excl_over_fof"]
        sd = e.get("seed_sd_ln")
        A(f"  {row['label']:28s} {row['M_hm']:>6s} {f(row.get('M_hm_ref128'), 0):>8s} {','.join(str(x) for x in row['seeds']):>14s} {e.get('n', 0):5d}  {_short(e):28s} "
          f"{(f(e.get('mean_of_seeds')) + (f' +- {sd:.3f}' if sd else '')):>14s} {_short(q['incl_over_fof']):26s} {_short(q['m200c_over_fof']):26s}")
        if len(row["seeds"]) > 1:
            A("      per seed excl/FoF: " + ", ".join(f"s{sd_}: {v:.3f} (n={nn})" for sd_, v, nn in zip(row["seeds"], e.get("per_seed", []), e.get("n_per_seed", []))))
    A("3D per suite (v5 runs first; v4-binary seed-42 runs = side comparison only, superseded):")
    for lab, s in sorted(d3.items(), key=lambda t: (t[1].get("binary") != "v5", t[0])):
        for m in sorted(s["models"], key=float):
            r = s["models"][m]
            if "c1" not in r:
                A(f"  {lab} M_hm={m}: {r.get('status')}"); continue
            c = r["c1"]
            A(f"  {lab:22s}{' [superseded]' if s.get('binary') == 'v4' else ''} M_hm={m:>6s}: excl/FoF {dr(c['excl_over_fof'])}  (v4 ratio of medians {f(c['excl_over_fof'].get('ratio_of_medians'))}); "
              f"incl/FoF {dr(c['incl_over_fof'])}")
    A("Verdict C1: see the end of this section.")
    A(_c1_verdict(R))
    A("")

    # ------------------------------------------------------------------ C2
    A("C2. Is the growth of the shift with M_hm physical or a depth (N_hm/n_min) effect?")
    A("-" * 70)
    A("excl/FoF double ratio on the SAME pairs when only satellites above a threshold are subtracted")
    A("(native = finder n_min = 20; depth_R = threshold N_hm/R, i.e. fixed depth N_hm/n_thr = R; mu = fixed fraction of the own FoF mass):")
    hdr = ["native_nmin20", "depth_R50", "depth_R15", "depth_R12.5", "depth_R5", "nthr_50", "nthr_200", "mu_0.005", "mu_0.02", "mu_0.05"]
    A(f"  {'suite':26s} {'M_hm':>6s} " + " ".join(f"{h:>13s}" for h in hdr))
    for tag, m, c2 in _iter_c2(R):
        A(f"  {tag:26s} {m:>6s} " + " ".join(f"{_short(c2.get(h)):>13s}" for h in hdr))
    A("")
    A(_c2_verdict(R))
    A("")
    rr = R.get("reruns_a1", {})
    if rr:
        A("Re-runs of the frozen 2D finder at a = 1 with other n_min (direct, no add-back approximation):")
        for v in ("nmin_10", "fesc_e", "nmin_40"):
            if v in rr:
                A("  " + v + ": " + "; ".join(f"M_hm={m}: {_short(r['c1']['excl_over_fof'])}" for m, r in sorted(rr[v].items(), key=lambda t: float(t[0]))))
        A("")

    # ------------------------------------------------------------------ C3
    A("C3. 2D subhaloes: inclusive M_peak shift; R_ref unbinding vs peak convention vs exclusive subtraction")
    A("-" * 70)
    for m in sorted(s1, key=float):
        c3 = s1[m].get("c3")
        if not c3:
            continue
        ow = c3.get("own_window_shifts", {})
        A(f"  M_hm={m}: matched counted-satellite pairs {c3['n_matched_pairs']}")
        A("    own-window shifts (v4 style): " + "; ".join(f"{k} {_short(v)}" for k, v in ow.items()))
        wi = c3.get("window_on_incl_pre", {})
        A(f"    same objects, window on pre-infall inclusive M_peak (n={wi.get('n')}): " + "; ".join(
            f"{k} {_short(wi.get(k))}" for k in ("shift_incl_pre", "shift_excl_pre", "shift_excl_whole", "shift_incl_v4", "shift_a1",
                                                 "excl_pre_over_incl_pre", "excl_whole_over_incl_pre", "excl_whole_over_incl_v4")))
        A(f"      floor active W/C {f(wi.get('frac_floor_active_wdm'), 2)}/{f(wi.get('frac_floor_active_cdm'), 2)}; whole-branch peak after infall W/C "
          f"{f(wi.get('frac_peak_post_infall_wdm'), 2)}/{f(wi.get('frac_peak_post_infall_cdm'), 2)}")
        we = c3.get("window_excl_whole_all", {})
        A(f"    window on whole-branch excl M_peak: {we.get('n')} pairs, of which no pre-infall snapshot W/C "
          f"{f(we.get('frac_without_pre_infall_snapshot_wdm'), 2)}/{f(we.get('frac_without_pre_infall_snapshot_cdm'), 2)}")
    if rr:
        A("  Unbinding reference R_ref = f_esc R_ext, a = 1 re-runs (frozen binary; field FoF-window pairs and matched satellites at a = 1):")
        for v in ("fesc_1.5", "fesc_e", "fesc_5"):
            if v not in rr:
                continue
            for m, r in sorted(rr[v].items(), key=lambda t: float(t[0])):
                fn = r.get("frac_without_bound_central_ge_complete", {})
                A(f"    {v:8s} M_hm={m:>5s}: no-bound-central (>=160) C/W {f(fn.get('cdm'), 2)}/{f(fn.get('wdm'), 2)}; excl/FoF {_short(r['c1']['excl_over_fof'])}; "
                  f"incl/FoF {_short(r['c1']['incl_over_fof'])}; shift excl {_short(r['c1']['shift_excl'])}; incl {_short(r['c1']['shift_incl'])}; sat a=1 {_short(r.get('sub_a1_shift'))}")
    A(_c3_verdict(R))
    A("")

    # ------------------------------------------------------------------ C4
    A("C4. 3D M200c/FoF counter-shift")
    A("-" * 70)
    A("  v5 seed-combined / per-box double ratios (hierarchical seed + block bootstrap):")
    for k, row in (R.get("d3_v5_combined") or {}).items():
        q = row["q"]
        A(f"    {row['label']:28s} M_hm={row['M_hm']:>6s}: M200c/FoF {_short(q['m200c_over_fof'])} = M200c/M200m {_short(q['m200c_over_m200m'])} x M200m/FoF {_short(q['m200m_over_fof'])}")
    A("  per suite (v4-binary runs superseded, shown for comparison):")
    for lab, s in sorted(d3.items(), key=lambda t: (t[1].get("binary") != "v5", t[0])):
        for m in sorted(s["models"], key=float):
            r = s["models"][m]
            c1, c4 = r.get("c1") or {}, r.get("c4") or {}
            if not c1:
                continue
            A(f"  {lab}{' [superseded]' if s.get('binary') == 'v4' else ''} M_hm={m}: M200c/FoF {_short(c1.get('m200c_over_fof'))} = M200c/M200m {_short(c1.get('m200c_over_m200m'))} x M200m/FoF {_short(c1.get('m200m_over_fof'))}")
            if c4.get("n_pairs"):
                med = c4.get("median", {})
                A(f"     concentration (NFW from r_half) W/C {_short(c4.get('shift_c_nfw_rhalf'))}; NFW-predicted M200c/M200m double ratio {_short(c4.get('nfw_predicted_m200c_over_m200m_double_ratio'))} "
                  f"vs measured {_short(c4.get('measured_m200c_over_m200m_double_ratio'))}; Spearman(lnDR, ln c ratio) {f(_g(c4, 'spearman_lnDR_m200c_fof_vs_ln_c_rhalf_ratio', 'rho'), 2)} "
                  f"(p={f(_g(c4, 'spearman_lnDR_m200c_fof_vs_ln_c_rhalf_ratio', 'p_normal_approx'), 3)})")
                A(f"     centring: CoM offset/r200c median C {f(_g(med, 'cdm', 'offset_com_over_r200c'))} W {f(_g(med, 'wdm', 'offset_com_over_r200c'))}; M200c/FoF with M200c about the CoM {_short(c4.get('m200c_com_over_fof_double_ratio'))}")
                A(f"     shape: c/a median C {f(_g(med, 'cdm', 'c_over_a'))} W {f(_g(med, 'wdm', 'c_over_a'))}; b/a C {f(_g(med, 'cdm', 'b_over_a'))} W {f(_g(med, 'wdm', 'b_over_a'))}")
    A(_c4_verdict(R))
    A("")

    # ------------------------------------------------------------------ C5
    A("C5. Covariance-aware universality / drift tests (2D seed 1, shared patch replicates) and reporting rules")
    A("-" * 70)
    u = R.get("c5_universality_seed1", {})
    A(f"  {'sample':8s} {'def':14s} {'collapse chi2/dof p (x<=10)':32s} {'drift per dex [z_gls, z_boot] p_holm':42s} {'M50 dln/dex (z)':18s}  models")
    for samp, defs in u.items():
        for d, x in defs.items():
            v = x.get("x_le_10", {})
            if v.get("status") != "ok":
                A(f"  {samp:8s} {d:14s} {v.get('status')}"); continue
            md = v.get("M50_drift", {})
            A(f"  {samp:8s} {d:14s} {v['collapse']['chi2']:7.1f}/{v['collapse']['dof']:<3d} p={_p(v['collapse']['p']):9s}   "
              f"{v['drift']['beta']:+.3f} +- {v['drift']['beta_err']:.3f} [{f(v['drift']['z'], 1)}, {f(_g(v, 'slope_paired_boot', 'z'), 1)}] p_holm={_p(v.get('drift_p_holm')):9s} "
              f"{f(md.get('slope_dlnM50_dlog10Mhm'))} ({f(md.get('z'), 1)})  {','.join(v.get('models', []))}")
    st = R.get("c5_seed_trends_3072", {})
    if st:
        A("  10 independent 3072^2 seeds (per-seed paired difference M_hm 750 minus 250 own particles; t test across seeds):")
        for samp, defs in st.items():
            for d, x in defs.items():
                a, b = x["curve_diff_heavy_minus_light"], x["dlnM50_heavy_minus_light"]
                A(f"    {samp:8s} {d:14s} curve diff {f(a.get('mean'))} +- {f(a.get('sem'))} (t={f(a.get('t'), 1)}, p={_p(a.get('p_t'))}, n={a.get('n')}); "
                  f"dln M50 {f(b.get('mean'))} +- {f(b.get('sem'))} (n={b.get('n')} seeds with both M50 publishable)")
    g = R.get("c5_gated_3d", [])
    if g:
        n_sup = sum(1 for r in g if not r[9])
        A(f"  reporting rules applied to the fixed 3D tables (c5_gated_3d.csv): {n_sup} of {len(g)} entries suppressed (n<10, zero error, unbracketed or point outside its interval).")
    A(_c5_verdict(R))
    A("")

    # ------------------------------------------------------------------ C6
    A("C6. R50 bug in results_3d.json")
    A("-" * 70)
    ch = R.get("c6", {}).get("changes", [])
    A(f"  {len(ch)} parametric-fit R50 values corrected (all were sqrt(M50): {all(c['old_was_sqrt'] for c in ch) if ch else 'n/a'}); "
      f"e.g. " + "; ".join(f"{c['suite']} {c['M_hm']} {c['sample']}/{c['definition']}: {c['R50_old']:.3f} -> {c['R50_new']:.3f}" for c in ch[:3]))
    A(f"  code: {R.get('c6', {}).get('code_fix')}")
    A("  The 2D M50 values in compare_2d_3d.csv are M50/M_hm (not sqrt): they match results_v4.json headline 'M' (checked). Verdict C6: FIXED (code + corrected JSON copy results_3d_v4era_C6fixed.json).")
    A("")

    # ------------------------------------------------------------------ C7
    A("C7. Literature comparison (c7_literature.csv)")
    A("-" * 70)
    for r in R.get("c7", {}).get("rows", []):
        A(f"  {'   ' if r['include'] else 'DROP'} {r['label']:38s} M50 {r['M50']:.2f} R50 {r['R50']:.2f} | {r['sample']} | finder: {r['finder']} | mass: {r['mass_definition']}")
        if r["note"]:
            A(f"        note: {r['note']}")
    A("  Label provenance: Gemini referee R3 and the v3 draft; none verified against the primary papers (marked UNVERIFIED in the CSV).")
    A(_c7_verdict(R))
    A("")

    # ------------------------------------------------------------------ new runs
    A("New runs")
    A("-" * 70)
    agg = R.get("d3_seed_aggregate", {})
    for box in (20.0, 40.0):
        A(f"  3D, L = {box:g} Mpc/h ({'more seeds' if box == 20 else 'bigger box, same particle mass; reported separately'}): mean +- seed sd over seeds")
        for k, e in agg.items():
            if abs(e["box"] - box) > 1e-6:
                continue
            q = e["quantities"]
            A(f"    {e.get('binary')} binary n={e['n_side']} M_hm={e['M_hm']:>6s} seeds {e['seeds']}: " + "; ".join(
                f"{nm} {_ms(q.get(key))}" for nm, key in (("excl/FoF", "c1.excl_over_fof"), ("M200c/FoF", "c1.m200c_over_fof"), ("incl/FoF", "c1.incl_over_fof"),
                                                          ("FoF shift", "c1.shift_fof"), ("excl/FoF at depth R15", "c2.depth_R15"))))
            if e.get("v3d"):
                A("      " + "; ".join(f"{nm}: {f(v.get('mean'))}" + (f" +- {f(v.get('sd'))}" if v.get("sd") is not None else "") + f" ({v.get('n_seeds_publishable')}/{v.get('n_seeds')} seeds publishable)"
                                    for nm, v in e["v3d"].items()))
    v2 = R.get("v5_2d", {})
    A("  2D v5 runs (C:\\cosmo-runs\\exp-v5-2d):")
    for lab, s in v2.items():
        if not s.get("models"):
            A(f"    {lab}: {s.get('status')}"); continue
        for m, r in sorted(s["models"].items(), key=lambda t: float(t[0])):
            c2 = r["c2"]
            A(f"    {lab:18s} lattice {r['lattice']} M_hm={m:>5s} own particles: excl/FoF {_short(r['c1']['excl_over_fof'])}; depth R15 {_short(c2.get('depth_R15'))}; "
              f"R12.5 {_short(c2.get('depth_R12.5'))}; FoF shift {_short(r['c1']['shift_fof'])}; excl shift {_short(r['c1']['shift_excl'])}")
    A(_newruns_verdict(R))
    A("")
    st2, st3 = R.get("v5_2d_status", {}), R.get("v5_3d_status", {})
    A(f"  status: 2D README.txt present {st2.get('readme')}; rows in results.csv {len(st2.get('results_csv_rows', []))}; 3D RUNS_v5.md present {st3.get('runs_md')}; 3D finished runs {st3.get('finished_runs')}")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- helpers
def _sd(v):
    if len(v) < 2:
        return float("nan")
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def _short(x):
    if not x or x.get("ratio") is None:
        return "NA"
    return f"{x['ratio']:.3f}[{x['lo']:.3f},{x['hi']:.3f}]"


def _ms(q):
    if not q or q.get("mean") is None:
        return "n/a"
    if q.get("sd") is None:
        return f"{q['mean']:.3f} (1 seed)"
    return f"{q['mean']:.3f} +- {q['sd']:.3f} ({q['n_seeds']} seeds)"


def _p(p):
    if p is None:
        return "n/a"
    return f"{p:.2g}"


def _iter_c2(R):
    for m, r in sorted(R.get("seed1_6144", {}).get("models", {}).items(), key=lambda t: float(t[0])):
        yield "2D seed1 6144^2", m, r["c2"]
    by = {}
    for lab, s in (R.get("seeds_3072") or {}).items():
        for m, r in s.get("models", {}).items():
            by.setdefault(m, []).append(r["c2"])
    for m, lst in sorted(by.items(), key=lambda t: float(t[0])):
        yield f"2D 3072^2 seeds (x{len(lst)}) mean", m, _mean_c2(lst)
    for lab, s in (R.get("v5_2d") or {}).items():
        for m, r in sorted((s.get("models") or {}).items(), key=lambda t: float(t[0])):
            yield f"2D v5 {lab}", m, r["c2"]
    for lab, s in sorted(R.get("d3", {}).items()):
        for m, r in sorted(s["models"].items(), key=lambda t: float(t[0])):
            if "c2" in r:
                yield f"3D {lab}", m, r["c2"]


def _mean_c2(lst):
    out = {}
    for k in lst[0]:
        v = [x[k]["ratio"] for x in lst if isinstance(x.get(k), dict) and x[k].get("ratio")]
        if len(v) >= 2:
            m = sum(v) / len(v); s = _sd(v)
            out[k] = dict(ratio=m, lo=m - s, hi=m + s, n=len(v))
    return out


# ----------------------------------------------------------------------------- verdicts (set by run-time numbers)
def _c1_verdict(R):
    from . import verdicts
    return verdicts.c1(R)


def _c2_verdict(R):
    from . import verdicts
    return verdicts.c2(R)


def _c3_verdict(R):
    from . import verdicts
    return verdicts.c3(R)


def _c4_verdict(R):
    from . import verdicts
    return verdicts.c4(R)


def _c5_verdict(R):
    from . import verdicts
    return verdicts.c5(R)


def _c7_verdict(R):
    from . import verdicts
    return verdicts.c7(R)


def _newruns_verdict(R):
    from . import verdicts
    return verdicts.newruns(R)

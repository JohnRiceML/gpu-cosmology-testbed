#!/usr/bin/env python
"""Investigate the two smoke-test flags of the exp-v4 suite (writes smoke_flags.json).

  (1) emulator closure: N_direct (WDM subhaloes counted) against N_emu (CDM subhaloes weighted by
      the fitted suppression), per model, in exclusive M_peak and at the CDM partner's M_peak;
  (2) non-monotonic satellite counts: subhaloes above the completeness limit in the 30 most
      massive groups, per model, under several host selections and mass definitions, with the
      CDM count on the same groups, the run-to-run floor (control vs control_repeat) and the
      seed-to-seed scatter.

    python analysis/v4/flags_check.py [--out D:\\cosmo-runs\\experiments\\exp-v4\\analysis_v4]
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import core, io, matching as mt
from v4lib import stats as st

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default=r"D:\cosmo-runs\experiments\exp-v4")
ap.add_argument("--seeds", default=r"D:\cosmo-runs\experiments\exp-v4-seeds")
ap.add_argument("--conv", default=r"D:\cosmo-runs\experiments\conv-20261021")
ap.add_argument("--out", default=None)
ap.add_argument("--seed", type=int, default=20261129)
a = ap.parse_args()
out = a.out or os.path.join(a.exp, "analysis_v4")
cache = os.path.join(out, "cache")
cfg = core.Config(seed=a.seed)
res = json.load(open(os.path.join(out, "results_v4.json"), encoding="utf-8"))
jf = res["main"]["joint_fit"]["sub_all"]
MC = cfg.m_complete


def sats(M, hrows, key="b_mpeak"):
    """per-host arrays of counted-satellite masses"""
    s, hr = core.counted_sats(M)
    return [getattr(M, key)[s & (hr == h)] for h in hrows]


def boot(cw, cc, label):
    cw, cc = np.asarray(cw, float), np.asarray(cc, float)
    w = st.boot_weights(st.rng_for(a.seed, label), len(cw), 2000)
    rb = (w @ cw) / (w @ cc)
    return float(cw.sum() / cc.sum()), float(rb.std(ddof=1))


cdm_dir, wdm, _ = io.find_models(a.exp)
C = io.load_model(cdm_dir, cache)
top_c = np.argsort(-C.h_nfof, kind="stable")[:30]
R = dict(note="counts are surviving subhaloes inside R_host with mass >= 160 particles; 'top30' = the 30 most massive groups", models={})
own_c = sats(C, top_c)
R["cdm_own_top30"] = dict(n160=int(sum((m >= MC).sum() for m in own_c)), n200=int(sum((m >= 200).sum() for m in own_c)), host_mass_sum=float(C.h_nfof[top_c].sum()))
for mhm, d in wdm.items():
    W = io.load_model(d, cache)
    hc, hw, _ = core.pair_hosts(C, W, cfg)
    k = np.isin(hc, top_c)
    pc, pw = hc[k], hw[k]
    e = dict(n_pairs=int(k.sum()))
    # (2) counts
    top_w = np.argsort(-W.h_nfof, kind="stable")[:30]
    ow = sats(W, top_w)
    e["own_top30"] = dict(n160=int(sum((m >= MC).sum() for m in ow)), n200=int(sum((m >= 200).sum() for m in ow)), host_mass_sum=float(W.h_nfof[top_w].sum()),
                          n160_per_host_mass_rel_cdm=float(sum((m >= MC).sum() for m in ow) / W.h_nfof[top_w].sum() / (R["cdm_own_top30"]["n160"] / R["cdm_own_top30"]["host_mass_sum"])))
    for key, lab in (("b_mpeak", "excl"), ("b_mpeak_incl", "incl")):
        sc, sw = sats(C, pc, key), sats(W, pw, key)
        for cut in (MC, 200.0, 320.0):
            cw = [(m >= cut).sum() for m in sw]; cc = [(m >= cut).sum() for m in sc]
            r, er = boot(cw, cc, f"flag|{len(cw)}")
            e[f"paired_{lab}_ge{int(cut)}"] = dict(n_wdm=int(sum(cw)), n_cdm=int(sum(cc)), ratio=r, err=er)
        cw = [(m >= MC).sum() for m in sw]; cc = [(m >= MC).sum() for m in sc]
        hr = W.h_nfof[pw].sum() / C.h_nfof[pc].sum()
        e[f"paired_{lab}_ge160_hostnorm"] = dict(host_mass_ratio=float(hr), ratio=float(sum(cw) / sum(cc) / hr))
    # partner-mass recount and closure
    s_w, hr_w = core.counted_sats(W)
    unit = np.full(len(W.h_id), -1); unit[pw] = np.arange(len(pw))
    iw = np.where(s_w & (unit[np.where(hr_w >= 0, hr_w, 0)] >= 0))[0]
    p, _, _ = mt.match(W.b_tr[iw], W.b_mpeak[iw], C.b_tr, C.b_mpeak, C.b_surv, C.lattice, C.box)
    mpart = np.where(p >= 0, C.b_mpeak[np.where(p >= 0, p, 0)], W.b_mpeak[iw])
    u = unit[hr_w[iw]]
    cw = np.bincount(u[mpart >= MC], minlength=len(pw)); sc = sats(C, pc)
    cc = [(m >= MC).sum() for m in sc]
    r, er = boot(cw, cc, f"flag|{len(cw)}")
    e["paired_partner_excl_ge160"] = dict(n_wdm=int(cw.sum()), n_cdm=int(sum(cc)), ratio=r, err=er)
    # (1) closure with the joint fits of results_v4.json: N_emu = sum over CDM subhaloes of f(M/M_hm)
    for fitkey, wcount, lab in (("excl", [(m >= MC).sum() for m in sats(W, pw)], "excl"), ("excl_partner", cw, "partner")):
        f = jf[fitkey]
        emu = np.array([st.supp(m[m >= MC] / mhm, f["M50"], f["s"], f["beta"]).sum() for m in sc])
        r, er = boot(wcount, emu, f"flag|{len(emu)}")
        e[f"closure_{lab}"] = dict(n_direct=int(np.sum(wcount)), n_emu=float(emu.sum()), direct_over_emu=r, err=er, emu_over_direct=1 / r,
                                   fit=dict(M50=f["M50"], s=f["s"], beta=f["beta"]))
    R["models"][f"{mhm:g}"] = e
# run-to-run floor: CDM control vs control_repeat, same top-30 groups (paired by tracers)
try:
    A = io.load_model(os.path.join(a.conv, "control", "cdm"), cache); B = io.load_model(os.path.join(a.conv, "control_repeat", "cdm"), cache)
    B.mhm = 1e9   # treated as the "WDM" side for pairing only
    hc, hw, _ = core.pair_hosts(A, B, cfg)
    k = np.isin(hc, np.argsort(-A.h_nfof, kind="stable")[:30])
    cw = [(m >= MC).sum() for m in sats(B, hw[k])]; cc = [(m >= MC).sum() for m in sats(A, hc[k])]
    r, er = boot(cw, cc, "floor")
    R["run_to_run_floor_cdm_repeat_over_control"] = dict(n_pairs=int(k.sum()), n_repeat=int(sum(cw)), n_control=int(sum(cc)), ratio=r, boot_err=er)
except Exception as ex_:   # the floor is context, not a requirement
    R["run_to_run_floor_cdm_repeat_over_control"] = dict(error=str(ex_))
# seed scatter of the same count ratio (3072^2)
ss = {}
for name in sorted(os.listdir(a.seeds)) if os.path.isdir(a.seeds) else []:
    cd, wd, _ = io.find_models(os.path.join(a.seeds, name))
    if not cd:
        continue
    Cs = io.load_model(cd, cache)
    tc = np.argsort(-Cs.h_nfof, kind="stable")[:30]
    for mhm, d in wd.items():
        Ws = io.load_model(d, cache)
        hc, hw, _ = core.pair_hosts(Cs, Ws, cfg)
        k = np.isin(hc, tc)
        nw = sum((m >= MC).sum() for m in sats(Ws, hw[k])); nc = sum((m >= MC).sum() for m in sats(Cs, hc[k]))
        ss.setdefault(f"{mhm:g}", {})[name] = dict(n_wdm=int(nw), n_cdm=int(nc), ratio=float(nw / nc), n_cdm_own_top30=int(sum((m >= MC).sum() for m in sats(Cs, tc))))
R["seeds_3072"] = {k: dict(per_seed=v, ratio_mean=float(np.mean([x["ratio"] for x in v.values()])), ratio_sd=float(np.std([x["ratio"] for x in v.values()], ddof=1)),
                           cdm_count_mean=float(np.mean([x["n_cdm_own_top30"] for x in v.values()])), cdm_count_sd=float(np.std([x["n_cdm_own_top30"] for x in v.values()], ddof=1)))
                   for k, v in ss.items() if len(v) > 1}
json.dump(R, open(os.path.join(out, "smoke_flags.json"), "w"), indent=1)
print("CDM own top-30:", R["cdm_own_top30"])
for k, e in R["models"].items():
    print(f"M_hm={k:6s} pairs {e['n_pairs']} own-top30 N160 {e['own_top30']['n160']} N200 {e['own_top30']['n200']} (per host mass rel. CDM {e['own_top30']['n160_per_host_mass_rel_cdm']:.3f}) | "
          f"paired excl160 {e['paired_excl_ge160']['n_wdm']}/{e['paired_excl_ge160']['n_cdm']} = {e['paired_excl_ge160']['ratio']:.3f}+-{e['paired_excl_ge160']['err']:.3f}; "
          f"hostnorm {e['paired_excl_ge160_hostnorm']['ratio']:.3f} (hosts x{e['paired_excl_ge160_hostnorm']['host_mass_ratio']:.3f}); incl {e['paired_incl_ge160']['ratio']:.3f}+-{e['paired_incl_ge160']['err']:.3f}; "
          f"partner {e['paired_partner_excl_ge160']['ratio']:.3f}+-{e['paired_partner_excl_ge160']['err']:.3f} | closure direct/emu excl {e['closure_excl']['direct_over_emu']:.3f}+-{e['closure_excl']['err']:.3f} "
          f"(emu/direct {e['closure_excl']['emu_over_direct']:.3f}); partner {e['closure_partner']['direct_over_emu']:.3f}+-{e['closure_partner']['err']:.3f}")
print("floor:", R["run_to_run_floor_cdm_repeat_over_control"])
for k, v in R["seeds_3072"].items():
    print(f"seeds M_hm={k}: WDM/CDM count ratio mean {v['ratio_mean']:.3f} sd {v['ratio_sd']:.3f}; CDM top-30 count mean {v['cdm_count_mean']:.0f} sd {v['cdm_count_sd']:.0f}")

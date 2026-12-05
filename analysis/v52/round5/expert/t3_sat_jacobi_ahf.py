# Round 5h copy of t3_sat_jacobi_ahf.py (expert_tests); output redirected to COSMO_RUNS/analysis_v52/round5/expert_tests.
"""Test 3 (read-only): finder-independent a=1 masses for the Table 7 satellite pairs at 128^3 (L20).
Retained fraction = M(a=1) / M_excl,pre (our pre-infall exclusive peak, as in Table 7), double ratio WDM/CDM, with
M(a=1) taken as
  bound : our finder's n_last (Table 7 numerator; recomputed here on the same subset)
  rJ    : all particles within the point-mass Jacobi radius r_J = d (m / 3 M_host(<d))^(1/3), iterated (m = M(<r_J))
  rJbg  : same, minus the host's local background (mean density of the shell [d-r_J, d+r_J] about the host centre)
  ahf   : npart of the smallest AHF (VescTune 1.5) object holding the most of our subhalo's 20 most-bound tracer IDs
          (>= 5 of them), only if that object is an AHF subhalo (not a top-level host)
Only pairs whose two branches survive to a = 1 as satellites. Medians of per-pair ratios, 16-84% bootstrap
over seeds then pairs. Writes only to the scratchpad."""
import os, sys, json
import numpy as np
AN = r"C:\Users\ricej\OneDrive\Documents\RustGames\gpu-cosmology-testbed\analysis"
sys.path[:0] = [os.path.join(AN, "ahf"), os.path.join(AN, "v51"), os.path.join(AN, "v3d")]
from v51lib import d3
from v3dlib import io as io3
import ahf_crosscheck as X
R3 = r"C:\cosmo-runs\exp-3d"
P = dict(np.load(r"C:\cosmo-runs\analysis_v52\satellites_timing\pairs.npz"))
DL = np.log(1.0 / 0.9284)            # snapshot spacing near a = 1
n = len(P["seed"])
M_at = {k: np.full(n, np.nan) for k in ("bound_w", "bound_c", "rJ_w", "rJ_c", "rJbg_w", "rJbg_c", "ahf_w", "ahf_c")}
cache = {}


def load(name):
    if name in cache:
        return cache[name]
    M = io3.load(os.path.join(R3, name, "finder"), name)
    pos = d3.read_positions(os.path.join(R3, name))
    G = d3.Grid(pos, M.box)
    A = X.AHF(os.path.join(r"D:\cargo-target\tmp\ahf\npz", name + ".npz"))
    owner = np.full(len(pos), -1, np.int64)
    for i in np.argsort(-A.npart):
        owner[A.members(i)] = i
    last = M.b_end_snap.max()
    cache.clear()
    cache[name] = (M, pos, G, A, owner, last)
    return cache[name]


def count(G, pos, c, R, box):
    idx, _, _ = G.around(c, R)
    return len(idx)


def masses(name, b):
    M, pos, G, A, owner, last = load(name)
    if not (M.b_surv[b] and M.b_end_snap[b] == last):
        return None
    s = int(M.b_end_sid[b])
    if M.s_cen[s] or M.s_gid[s] < 0:
        return None
    g = int(M.s_gid[s]); hc = M.h_pos[g]; sc = M.s_pos[s]
    dv = (sc - hc + M.box / 2) % M.box - M.box / 2
    d = float(np.sqrt((dv ** 2).sum()))
    Mh = count(G, pos, hc, d, M.box)
    out = dict(bound=float(M.s_n[s]))
    for bg in (False, True):
        m = float(M.s_n[s])
        for _ in range(20):
            rJ = d * (max(m, 1.0) / (3.0 * Mh)) ** (1 / 3)
            mm = float(count(G, pos, sc, rJ, M.box))
            if bg:
                lo, hi = max(d - rJ, 0.0), d + rJ
                shell = count(G, pos, hc, hi, M.box) - count(G, pos, hc, lo, M.box)
                rho = shell / (4 / 3 * np.pi * (hi ** 3 - lo ** 3))
                mm -= rho * 4 / 3 * np.pi * rJ ** 3
            mm = max(mm, 1.0)
            if abs(mm - m) < 0.5:
                m = mm; break
            m = mm
        out["rJbg" if bg else "rJ"] = m
    tr = M.s_tr[s]; tr = tr[tr >= 0]
    o = owner[tr]; o = o[o >= 0]
    out["ahf"] = np.nan
    if o.size:
        v, c = np.unique(o, return_counts=True)
        i = int(v[np.argmax(c)])
        if c.max() >= 5 and not A.top[i]:
            out["ahf"] = float(A.npart[i])
    return out


sel = np.where(P["suite"] == "L20")[0]
order = sorted(sel, key=lambda i: (P["seed"][i], P["mhm"][i]))
for side in ("c", "w"):
    for i in sorted(order, key=lambda i: (f"cdm_s{P['seed'][i]}" if side == "c" else f"wdm{int(P['mhm'][i])}_s{P['seed'][i]}")):
        name = f"cdm_s{P['seed'][i]}" if side == "c" else f"wdm{int(P['mhm'][i])}_s{P['seed'][i]}"
        r = masses(name, int(P[f"{side}_branch"][i]))
        if r:
            for k_, v_ in r.items():
                M_at[f"{k_}_{side}"][i] = v_
    print("done side", side, flush=True)
rng = np.random.default_rng(2)


def boot(x, seed, nb=2000):
    us = np.unique(seed); b = []
    for _ in range(nb):
        ss = rng.choice(us, len(us))
        b.append(np.median(np.concatenate([rng.choice(x[seed == s_], (seed == s_).sum()) for s_ in ss])))
    return np.exp(np.percentile(b, [16, 84]))


ids = P["ids"].astype(bool)
sync = np.abs(np.log(P["aw"] / P["ac"])) <= 1.01 * DL
res = {}
for m in (300.0, 1000.0):
    for lab, extra in (("ID", ids), ("ID_sync", ids & sync), ("all", np.ones(n, bool))):
        base = (P["suite"] == "L20") & (P["mhm"] == m) & extra & np.isfinite(M_at["bound_w"]) & np.isfinite(M_at["bound_c"])
        line = {"n_surviving_both": int(base.sum())}
        for est in ("bound", "rJ", "rJbg", "ahf"):
            k = base & np.isfinite(M_at[f"{est}_w"]) & np.isfinite(M_at[f"{est}_c"])
            if k.sum() < 8:
                line[est] = dict(n=int(k.sum())); continue
            lr = np.log(M_at[f"{est}_w"][k] / P["excl_pre_w"][k]) - np.log(M_at[f"{est}_c"][k] / P["excl_pre_c"][k])
            lo, hi = boot(lr, P["seed"][k])
            # same subset, bound-mass numerator, for a like-for-like comparison
            lb = np.log(M_at["bound_w"][k] / P["excl_pre_w"][k]) - np.log(M_at["bound_c"][k] / P["excl_pre_c"][k])
            line[est] = dict(n=int(k.sum()), median=float(np.exp(np.median(lr))), ci=[float(lo), float(hi)],
                             mean=float(np.exp(lr.mean())), bound_same_subset=float(np.exp(np.median(lb))))
        res[f"L20_{int(m)}_{lab}"] = line
        print(f"L20 M_hm {int(m)} {lab}: surviving-both {line['n_surviving_both']}")
        for est in ("bound", "rJ", "rJbg", "ahf"):
            e = line[est]
            if "median" in e:
                print(f"   {est:5s} n={e['n']:3d} median {e['median']:.3f} [{e['ci'][0]:.3f},{e['ci'][1]:.3f}] mean {e['mean']:.3f}  (bound on same subset {e['bound_same_subset']:.3f})")
            else:
                print(f"   {est:5s} n={e['n']} (too few)")
# how big is r_J relative to the bound mass: median M_rJbg / n_last per cosmology
for side in ("c", "w"):
    k = np.isfinite(M_at[f"rJbg_{side}"]) & (P["suite"] == "L20")
    print(side, "median M(<rJ)/bound", np.median(M_at[f"rJ_{side}"][k] / M_at[f"bound_{side}"][k]).round(2),
          " bg-subtracted", np.median(M_at[f"rJbg_{side}"][k] / M_at[f"bound_{side}"][k]).round(2),
          " AHF/bound", np.nanmedian(M_at[f"ahf_{side}"][k] / M_at[f"bound_{side}"][k]).round(2))
OUTD = os.path.join(os.environ.get("COSMO_RUNS", r"C:\cosmo-runs"), "analysis_v52", "round5", "expert_tests")
json.dump(res, open(os.path.join(OUTD, "t3_sat_jacobi_ahf.json"), "w"), indent=1)

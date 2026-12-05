#!/usr/bin/env python
r"""Round 5 (referee R4 M1, v52d): host-level permutation p for the infall-timing correlation of Section 6.3.

satellites_timing.perm_p_host permutes the dt-vectors of whole CDM hosts only among hosts of the SAME pair
multiplicity within a seed; a host whose multiplicity is unique in its seed never moves, so its pairs stay at
their observed (x, dt) and the null is too narrow. This script (read-only on satellites_timing outputs) gives:

  eq_mult   the original scheme (reproduces perm_p_host), with the number of frozen pairs;
  all_hosts every host of a seed is permuted among all hosts of that seed; a receiving host of size n takes n
            dt values drawn with replacement from its source host when the sizes differ (all hosts move);
  strata    hosts permuted within broad multiplicity strata {1}, {2}, {>=3}, with the same resampling rule;
  pairs     pair-level permutation within seed (anti-conservative under clustering; reference only).

All are conditional on the five realisations; the hierarchical seed-and-host bootstrap of satellites_timing.json
(rho_boot) is the seed-resampled counterpart and is copied here for the table.

    python -I timing_perm_round5.py [--st C:\cosmo-runs\analysis_v52\satellites_timing] [--out C:\cosmo-runs\analysis_v52\round5]
"""
import argparse, json, math, os, sys, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import satellites_timing as stm  # noqa: E402

RUNS = os.environ.get("COSMO_RUNS", r"C:\cosmo-runs")
N_PERM = 20000


def host_blocks(seed, host, scheme):
    blocks = []
    for s_ in np.unique(seed):
        hs = [np.where((seed == s_) & (host == h))[0] for h in np.unique(host[seed == s_])]
        if scheme == "eq_mult":
            d = {}
            for idx in hs:
                d.setdefault(len(idx), []).append(idx)
            blocks.extend(v for v in d.values() if len(v) > 1)
        elif scheme == "all_hosts":
            blocks.append(hs)
        elif scheme == "strata":
            d = {}
            for idx in hs:
                d.setdefault(min(len(idx), 3), []).append(idx)
            blocks.extend(v for v in d.values() if len(v) > 1)
    return blocks


def perm_p(x, y, seed, host, scheme, key):
    rng = np.random.default_rng([20261130, 5, key])
    r0 = stm.spearman(x, y)
    if scheme == "pairs":
        groups = [np.where(seed == s_)[0] for s_ in np.unique(seed)]
    else:
        blocks = host_blocks(seed, host, scheme)
    moved = np.zeros(len(x), bool)
    if scheme != "pairs":
        for grp in blocks:
            for idx in grp:
                moved[idx] = True
    else:
        moved[:] = True
    null = np.empty(N_PERM)
    for b in range(N_PERM):
        yp = y.copy()
        if scheme == "pairs":
            for g in groups:
                yp[g] = y[rng.permutation(g)]
        else:
            for grp in blocks:
                order = rng.permutation(len(grp))
                for dst, src in zip(grp, order):
                    s_idx = grp[src]
                    if len(s_idx) == len(dst):
                        yp[dst] = y[s_idx]
                    else:
                        yp[dst] = y[rng.choice(s_idx, len(dst), replace=True)]
        null[b] = stm.spearman(x, yp)
    p = (np.sum(np.abs(null) >= abs(r0) - 1e-12) + 1) / (N_PERM + 1)
    return dict(rho=float(r0), p=float(p), null_mean=float(null.mean()), null_sd=float(null.std()),
                n_pairs=int(len(x)), n_frozen_pairs=int((~moved).sum()), n_blocks=int(len(blocks)) if scheme != "pairs" else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--st", default=os.path.join(RUNS, "analysis_v52", "satellites_timing"))
    ap.add_argument("--out", default=os.path.join(RUNS, "analysis_v52", "round5"))
    a = ap.parse_args()
    P = dict(np.load(os.path.join(a.st, "pairs.npz")))
    P["c_host"] = np.load(os.path.join(a.st, "hosts.npz"))["c_host"]
    J = json.load(open(os.path.join(a.st, "satellites_timing.json")))
    dt = stm.t_of_a(P["aw"]) - stm.t_of_a(P["ac"])
    okinf = (P["aw"] > 0) & (P["ac"] > 0) & np.isfinite(P["lr_excl_a1_over_excl_pre"])
    res = dict(meta=dict(n_perm=N_PERM, rng="default_rng([20261130, 5, crc32(sample|scheme)])",
                         note="two-sided p = (#|rho_null| >= |rho_obs| + 1)/(N+1); all permutations within seed"), samples={})
    samples = []
    for tag in ("L20", "L40"):
        for sname, sm in (("id", P["ids"]), ("all", np.ones(len(dt), bool))):
            samples.append((f"{tag}_{sname}", (P["suite"] == tag) & okinf & sm, ("pooled", f"{tag}_{sname}")))
    samples.append(("L20_1000_id", (P["suite"] == "L20") & (P["mhm"] == 1000.0) & okinf & P["ids"], ("cell", "L20_1000")))
    for name, k, src in samples:
        x, y, sd, ho = P["lr_excl_a1_over_excl_pre"][k], dt[k], P["seed"][k], P["c_host"][k]
        d = dict(n=int(k.sum()))
        for scheme in ("eq_mult", "all_hosts", "strata", "pairs"):
            d[scheme] = perm_p(x, y, sd, ho, scheme, zlib.crc32((name + scheme).encode()))
        if src[0] == "pooled":
            pj = J["pooled"][src[1]]
            d["published"] = dict(rho=pj["rho"], perm_p_host=pj["perm_p_host"], rho_boot=pj["rho_boot"], rho_boot_p2=pj["rho_boot_p2"],
                                  n_host_clusters=pj["n_host_clusters"])
        else:
            pj = J["cells"][src[1]]["strata"]["id"]["spearman"]
            d["published"] = dict(rho=pj["rho"], perm_p_host=pj["perm_p_host"], rho_boot=pj["rho_boot"], rho_boot_p2=pj["rho_boot_p2"])
        res["samples"][name] = d
        print(name, d["n"], {s: (round(d[s]["p"], 4), d[s]["n_frozen_pairs"]) for s in ("eq_mult", "all_hosts", "strata", "pairs")},
              "boot p2", d["published"]["rho_boot_p2"], flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "timing_perm_round5.json"), "w"), indent=1)
    print("written", os.path.join(a.out, "timing_perm_round5.json"))


if __name__ == "__main__":
    main()
